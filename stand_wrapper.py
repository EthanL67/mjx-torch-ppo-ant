import gymnasium as gym
import numpy as np


class StandingAntWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        # 1. Take a step in the base environment
        obs, default_reward, terminated, truncated, info = self.env.step(action)

        # 2. Extract information for our custom reward
        # In Ant-v4, obs[0] is the z-height of the torso
        z_height = obs[0]

        # info dictionary contains the velocity calculations from the engine
        x_vel = info.get('x_velocity', 0.0)
        y_vel = info.get('y_velocity', 0.0)

        # Calculate how much torque the motors are using
        action_penalty = np.sum(np.square(action))

        # 3. Calculate our custom "Standing" Reward
        # Reward being high up (target height is roughly 0.75 for Ant)
        height_reward = z_height * 2.0

        # Penalize moving in any direction
        movement_penalty = (abs(x_vel) + abs(y_vel)) * 1.5

        # Big bonus for staying alive, small penalty for energy usage
        alive_bonus = 1.0
        ctrl_cost = action_penalty * 0.1

        # Combine them into the final custom reward
        custom_reward = alive_bonus + height_reward - movement_penalty - ctrl_cost

        return obs, custom_reward, terminated, truncated, info


# --- Test the new wrapper ---
if __name__ == '__main__':
    # Initialize base environment
    base_env = gym.make("Ant-v5", render_mode="human")

    # Wrap it with our custom standing rules
    env = StandingAntWrapper(base_env)

    env.reset()
    print("Wrapped Ant ready. Goal: Stand still and tall.")

    for _ in range(500):
        # Random actions will still make it fall, but now the math
        # behind the scenes is rewarding it for standing!
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

        if terminated or truncated:
            env.reset()

    env.close()