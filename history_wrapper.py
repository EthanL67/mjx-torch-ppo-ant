import gymnasium as gym
import numpy as np
from collections import deque

class ActionHistoryWrapper(gym.Wrapper):
    def __init__(self, env, history_length=3):
        super().__init__(env)
        self.history_length = history_length

        # 1. Figure out the sizes of our arrays
        self.obs_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.shape[0]

        # 2. Expand the environment's observation space
        # New size = original observation + (action size * history length)
        new_obs_dim = self.obs_dim + (self.action_dim * self.history_length)

        # Tell Gymnasium the new size so our PPO script can dynamically read it
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(new_obs_dim,),
            dtype=np.float32
        )

        # 3. Create a double-ended queue (deque) to hold our rolling memory
        self.action_history = deque(maxlen=self.history_length)

    def _get_augmented_obs(self, base_obs):
        # Flatten our history of actions into a single 1D array
        history_array = np.array(self.action_history).flatten()

        # Stitch the base observation and the history together
        return np.concatenate((base_obs, history_array))

    def reset(self, **kwargs):
        base_obs, info = self.env.reset(**kwargs)

        # Fill the memory with zeros (doing nothing) at the start of the episode
        for _ in range(self.history_length):
            self.action_history.append(np.zeros(self.action_dim))

        return self._get_augmented_obs(base_obs), info

    def step(self, action):
        # 1. Take the step in the base environment
        base_obs, reward, terminated, truncated, info = self.env.step(action)

        # 2. Add the current action to our rolling memory
        self.action_history.append(action)

        # 3. Return the newly augmented observation
        augmented_obs = self._get_augmented_obs(base_obs)

        return augmented_obs, reward, terminated, truncated, info