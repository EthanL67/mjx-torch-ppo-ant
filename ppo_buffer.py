import torch
import numpy as np


class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def clear(self):
        # Wipes the memory clean after every training update
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.values[:]
        del self.dones[:]

    def compute_returns_and_advantages(self, last_value, gamma=0.99, lam=0.95):
        """
        Calculates the Generalized Advantage Estimation (GAE) for Vectorized Envs
        """
        # 1. Convert lists of arrays into NumPy arrays first (for speed), then to Tensors.
        # Shape becomes: [STEPS, ENVS]
        rewards = torch.tensor(np.array(self.rewards), dtype=torch.float32)
        dones = torch.tensor(np.array(self.dones), dtype=torch.float32)

        # Append last_value to the end of our values list to calculate the final step
        values_array = np.array(self.values + [last_value])
        values = torch.tensor(values_array, dtype=torch.float32)

        # 2. Create advantages tensor with the exact same [STEPS, ENVS] shape as rewards
        advantages = torch.zeros_like(rewards)
        last_gae_lam = torch.zeros_like(rewards[0])  # Shape: [ENVS]

        # Iterate backwards through the rollout
        for step in reversed(range(len(self.rewards))):
            next_non_terminal = 1.0 - dones[step]
            next_value = values[step + 1]

            # Temporal Difference (TD) Error for all 8 envs simultaneously
            delta = rewards[step] + gamma * next_value * next_non_terminal - values[step]

            # GAE formula accumulating backwards
            last_gae_lam = delta + gamma * lam * next_non_terminal * last_gae_lam
            advantages[step] = last_gae_lam

        # 3. Calculate the target returns.
        # We use values[:-1] to chop off the last_value we appended earlier.
        returns = advantages + values[:-1]

        # (Note: We removed the advantage normalization here because your
        # train_ppo_ant.py script already does it safely across the flattened batch!)

        # 4. Return as numpy arrays so train_ppo_ant.py can safely call .reshape(-1)
        return returns.numpy(), advantages.numpy()

    def get_tensors(self):
        # Convert lists to arrays, then flatten the (STEPS, ENVS) dimensions into one
        states_array = np.array(self.states)
        actions_array = np.array(self.actions)
        logprobs_array = np.array(self.logprobs)

        # We use .reshape(-1, dimension) to automatically merge steps and envs
        obs_dim = states_array.shape[-1]
        action_dim = actions_array.shape[-1]

        states = torch.tensor(states_array.reshape(-1, obs_dim), dtype=torch.float32)
        actions = torch.tensor(actions_array.reshape(-1, action_dim), dtype=torch.float32)
        logprobs = torch.tensor(logprobs_array.reshape(-1), dtype=torch.float32)

        return states, actions, logprobs