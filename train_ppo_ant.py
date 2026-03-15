import os
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import numpy as np
from gymnasium.vector import AsyncVectorEnv
from torch.utils.tensorboard import SummaryWriter

# Custom modules
from walk_wrapper import WalkingAntWrapper
from history_wrapper import ActionHistoryWrapper
from ppo_networks import Actor, Critic
from ppo_buffer import RolloutBuffer

# ==========================================
# 1. Hyperparameters
# ==========================================
NUM_ENVS = 24  # Number of parallel environments
MAX_ITERATIONS = 2000  # Total training iterations
ROLLOUT_STEPS = 128  # Steps per environment (256 * 8 = 2048 total batch size)
LEARNING_RATE = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPSILON = 0.2
EPOCHS = 10  # Number of times to train on the batch
BATCH_SIZE = 256  # Mini-batch size for the neural network update


# ==========================================
# 2. Environment Factory Function
# ==========================================
def make_env():
    """Factory function to generate independent environment instances."""

    def thunk():
        # 1. Base physics
        base_env = gym.make("Ant-v5", render_mode=None)
        # 2. Walking rules and smoothness penalties
        walk_env = WalkingAntWrapper(base_env, target_velocity=3.0)
        # 3. Action history memory (3 frames)
        env = ActionHistoryWrapper(walk_env, history_length=3)
        return env

    return thunk


# ==========================================
# EVERYTHING BELOW THIS LINE RUNS ONLY IN THE MAIN PROCESS
# ==========================================
if __name__ == '__main__':
    # --- Setup Vector Environment ---
    print(f"Spinning up {NUM_ENVS} parallel environments...")
    envs = AsyncVectorEnv([make_env() for _ in range(NUM_ENVS)])

    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.shape[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PPO on device: {device} | Obs Dim: {obs_dim} | Action Dim: {action_dim}")

    # --- Initialize Networks, Optimizers, and Tools ---
    actor = Actor(obs_dim, action_dim).to(device)
    critic = Critic(obs_dim).to(device)

    actor_optimizer = optim.Adam(actor.parameters(), lr=LEARNING_RATE)
    critic_optimizer = optim.Adam(critic.parameters(), lr=LEARNING_RATE)

    buffer = RolloutBuffer()
    writer = SummaryWriter(log_dir="runs/ppo_ant_vectorized")

    # --- Resume Logic ---
    CHECKPOINT_ACTOR = "ppo_ant_walker_actor.pth"
    CHECKPOINT_CRITIC = "ppo_ant_walker_critic.pth"
    CHECKPOINT_META = "ppo_ant_walker_meta.txt"

    start_iteration = 0

    if os.path.exists(CHECKPOINT_ACTOR) and os.path.exists(CHECKPOINT_CRITIC):
        print("Found existing checkpoints! Loading brains...")
        actor.load_state_dict(torch.load(CHECKPOINT_ACTOR, map_location=device))
        critic.load_state_dict(torch.load(CHECKPOINT_CRITIC, map_location=device))

        if os.path.exists(CHECKPOINT_META):
            with open(CHECKPOINT_META, "r") as f:
                start_iteration = int(f.read().strip())
            print(f"Resuming training exactly from iteration {start_iteration}!")
        else:
            print("No metadata found. Starting TensorBoard at iteration 0.")
    else:
        print("No checkpoints found. Starting from scratch...")

    # --- Tracking Variables for Vector Envs ---
    obs, _ = envs.reset()
    episode_rewards = []
    episode_metrics_history = []

    # Running totals for the 8 active environments
    current_ep_rewards = np.zeros(NUM_ENVS)
    current_ep_metrics = [{} for _ in range(NUM_ENVS)]

    # ==========================================
    # MAIN PPO LOOP
    # ==========================================
    for iteration in range(start_iteration, MAX_ITERATIONS):

        # --- PHASE 1: Data Collection (Rollout) ---
        for step in range(ROLLOUT_STEPS):
            obs_tensor = torch.FloatTensor(obs).to(device)

            with torch.no_grad():
                dist = actor(obs_tensor)
                action = dist.sample()
                logprob = dist.log_prob(action).sum(dim=-1)
                value = critic(obs_tensor).squeeze()

            # Clip outputs to physical bounds and step all 8 environments
            clipped_action = np.clip(action.cpu().numpy(), -1.0, 1.0)
            next_obs, rewards, terminateds, truncateds, infos = envs.step(clipped_action)

            dones = np.logical_or(terminateds, truncateds)

            # Update running totals
            current_ep_rewards += rewards

            for key, metric_array in infos.items():
                if key.startswith('metric_'):
                    for i in range(NUM_ENVS):
                        current_ep_metrics[i][key] = current_ep_metrics[i].get(key, 0.0) + metric_array[i]

            # Check for completed episodes
            for i in range(NUM_ENVS):
                if dones[i]:
                    episode_rewards.append(current_ep_rewards[i])
                    episode_metrics_history.append(current_ep_metrics[i].copy())
                    current_ep_rewards[i] = 0
                    current_ep_metrics[i] = {}

            # Save batched data to buffer
            buffer.states.append(obs)
            buffer.actions.append(action.cpu().numpy())
            buffer.logprobs.append(logprob.cpu().numpy())
            buffer.rewards.append(rewards)
            buffer.values.append(value.cpu().numpy())
            buffer.dones.append(dones)

            obs = next_obs

        # --- PHASE 2: Calculate Advantages ---
        with torch.no_grad():
            next_obs_tensor = torch.FloatTensor(next_obs).to(device)
            next_value = critic(next_obs_tensor).squeeze().cpu().numpy()

        # We pass the full batched lists to the buffer
        returns, advantages = buffer.compute_returns_and_advantages(next_value, GAMMA, GAE_LAMBDA)

        # --- PHASE 3: PPO Update ---
        # get_tensors() now flattens the [256, 8, dim] arrays into [2048, dim] tensors
        states, actions, old_logprobs = buffer.get_tensors()
        returns = torch.tensor(returns.reshape(-1), dtype=torch.float32).to(device)
        advantages = torch.tensor(advantages.reshape(-1), dtype=torch.float32).to(device)
        states = states.to(device)
        actions = actions.to(device)
        old_logprobs = old_logprobs.to(device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_size = states.size(0)
        indices = np.arange(dataset_size)

        for _ in range(EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, BATCH_SIZE):
                end = start + BATCH_SIZE
                mb_indices = indices[start:end]

                mb_states = states[mb_indices]
                mb_actions = actions[mb_indices]
                mb_old_logprobs = old_logprobs[mb_indices]
                mb_advantages = advantages[mb_indices]
                mb_returns = returns[mb_indices]

                # Actor Loss
                dist = actor(mb_states)
                new_logprobs = dist.log_prob(mb_actions).sum(dim=-1)
                ratios = torch.exp(new_logprobs - mb_old_logprobs)
                surr1 = ratios * mb_advantages
                surr2 = torch.clamp(ratios, 1 - CLIP_EPSILON, 1 + CLIP_EPSILON) * mb_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic Loss
                values = critic(mb_states).squeeze()
                critic_loss = nn.MSELoss()(values, mb_returns)

                # Backpropagation
                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()

                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()

        # --- PHASE 4: Cleanup and Logging ---
        buffer.clear()

        avg_reward = np.mean(episode_rewards[-50:]) if episode_rewards else 0
        print(f"Iteration {iteration + 1}/{MAX_ITERATIONS} | Avg Reward (last 50): {avg_reward:.2f}")

        # TensorBoard Logging
        writer.add_scalar("Training/Average_Reward", avg_reward, iteration)
        writer.add_scalar("Loss/Actor", actor_loss.item(), iteration)
        writer.add_scalar("Loss/Critic", critic_loss.item(), iteration)

        # Log custom metrics
        if episode_metrics_history:
            metric_keys = episode_metrics_history[0].keys()
            for key in metric_keys:
                avg_metric = np.mean([ep[key] for ep in episode_metrics_history[-50:] if key in ep])
                clean_name = key.replace('metric_', '')
                writer.add_scalar(f"Metrics/{clean_name}", avg_metric, iteration)

        # Clear history to prevent memory leaks
        episode_rewards = []
        episode_metrics_history = []

        # Save weights and metadata every 50 iterations
        if (iteration + 1) % 50 == 0:
            torch.save(actor.state_dict(), CHECKPOINT_ACTOR)
            torch.save(critic.state_dict(), CHECKPOINT_CRITIC)

            with open(CHECKPOINT_META, "w") as f:
                f.write(str(iteration + 1))

            print(f"=> Saved Checkpoint and metadata at iteration {iteration + 1}.")

    writer.close()
    envs.close()