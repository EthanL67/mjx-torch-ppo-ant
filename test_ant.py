import gymnasium as gym
import numpy as np


def run_mujoco_ant():
    # Ant-v4 is the standard MuJoCo environment (v5 is also available in newer updates)
    env = gym.make("Ant-v5", render_mode="human")

    state, info = env.reset()

    print("--- MuJoCo Ant Environment ---")
    print(f"Observation Space Shape: {env.observation_space.shape}")
    print(f"Action Space Shape: {env.action_space.shape}")
    print(f"Action Space High/Low Bounds: {env.action_space.low} to {env.action_space.high}")
    print("------------------------------")

    # Let a random agent flail around
    for step in range(1000):
        # In a continuous environment, .sample() generates an array of 8 random floats
        action = env.action_space.sample()

        state, reward, terminated, truncated, info = env.step(action)

        # The Ant 'terminates' if its torso flips over and hits the floor
        if terminated or truncated:
            print(f"Ant fell over at step {step}! Resetting...")
            state, info = env.reset()

    env.close()


if __name__ == '__main__':
    run_mujoco_ant()