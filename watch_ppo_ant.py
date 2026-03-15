import torch
import gymnasium as gym
import numpy as np

# Import our custom modules
from ppo_networks import Actor
from walk_wrapper import WalkingAntWrapper
from history_wrapper import ActionHistoryWrapper


def watch_trained_ant():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on: {device}")

    # 1. Setup the environment with rendering ON
    # We must chain the exact same wrappers used in training!
    base_env = gym.make("Ant-v5", render_mode="human")
    walk_env = WalkingAntWrapper(base_env, target_velocity=3.0)
    env = ActionHistoryWrapper(walk_env, history_length=3)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"Observation Dimension: {obs_dim} | Action Dimension: {action_dim}")

    # 2. Initialize the Actor network
    actor = Actor(obs_dim, action_dim).to(device)

    # Load the saved weights
    checkpoint_path = "ppo_ant_walker_actor.pth"
    try:
        actor.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Successfully loaded trained weights from {checkpoint_path}!")
    except FileNotFoundError:
        print(f"Could not find '{checkpoint_path}'. Did the training script save it yet?")
        return

    # Put the model in evaluation mode (disables things like dropout if you had it)
    actor.eval()

    # 3. Watch the Ant Walk
    for episode in range(5):  # Watch 5 full episodes
        obs, _ = env.reset()
        total_reward = 0

        print(f"--- Starting Episode {episode + 1} ---")

        while True:
            # Convert the observation to a PyTorch tensor
            obs_tensor = torch.FloatTensor(obs).to(device)

            with torch.no_grad():
                # CRITICAL: We use the mean_net directly for exact, deterministic torques
                # We do not want it randomly "exploring" while we are trying to test it.
                action = actor.mean_net(obs_tensor).cpu().numpy()

            # CRITICAL: Clip the network's outputs to the physical bounds of the motors
            action = np.clip(action, -1.0, 1.0)

            # Step the environment
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                print(f"Episode finished! Total walking reward: {total_reward:.2f}")
                break

    env.close()


if __name__ == '__main__':
    watch_trained_ant()