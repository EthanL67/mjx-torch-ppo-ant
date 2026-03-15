import gymnasium as gym
import numpy as np

class WalkingAntWrapper(gym.Wrapper):
    def __init__(self, env, target_velocity=3.0):
        super().__init__(env)
        self.target_velocity = target_velocity

        # Add memory of the last action to calculate smoothness
        self.prev_action = np.zeros(env.action_space.shape)

    def step(self, action):
        obs, default_reward, terminated, truncated, info = self.env.step(action)

        z_height = obs[0]
        x_vel = info.get('x_velocity', 0.0)
        y_vel = info.get('y_velocity', 0.0)

        # In MuJoCo Ant, the observation array contains joint velocities.
        # We extract them to penalize wild, flailing movements.
        joint_velocities = obs[13:27]

        # --- 1. Forward Reward & Posture ---
        forward_reward = min(x_vel, self.target_velocity)
        posture_reward = z_height * 1.0
        drift_penalty = abs(y_vel) * 0.5

        # --- 2. Reduced Alive Bonus ---
        alive_bonus = 0.1  # Reduced so it isn't afraid to lift its feet

        # --- 3. Energy and Velocity Limits ---
        ctrl_cost = np.sum(np.square(action)) * 0.1
        # Penalize joints moving too fast (stops the rapid "rowing")
        joint_vel_penalty = np.sum(np.square(joint_velocities)) * 0.01

        # --- 4. The Smoothness Penalty (Crucial Fix) ---
        # Penalize drastically changing motor torques from frame to frame
        smoothness_penalty = np.sum(np.square(action - self.prev_action)) * 0.25

        # Save current action for the next frame
        self.prev_action = action.copy()

        # Combine everything
        custom_reward = (forward_reward + posture_reward + alive_bonus
                         - drift_penalty - ctrl_cost - joint_vel_penalty - smoothness_penalty)

        # --- PACK METRICS INTO INFO DICT ---
        info['metric_forward_reward'] = forward_reward
        info['metric_posture_reward'] = posture_reward
        info['metric_alive_bonus'] = alive_bonus
        info['metric_drift_penalty'] = -drift_penalty  # Make penalties negative for the graph
        info['metric_ctrl_penalty'] = -ctrl_cost
        info['metric_joint_vel_penalty'] = -joint_vel_penalty
        info['metric_smoothness_penalty'] = -smoothness_penalty

        return obs, custom_reward, terminated, truncated, info

    def reset(self, **kwargs):
        # Clear the action memory when the environment resets
        self.prev_action = np.zeros(self.env.action_space.shape)
        return self.env.reset(**kwargs)


# --- Test the new wrapper ---
if __name__ == '__main__':
    base_env = gym.make("Ant-v5", render_mode="human")
    env = WalkingAntWrapper(base_env)

    env.reset()
    print("Wrapped Ant ready. Goal: Walk forward smoothly.")

    for _ in range(500):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()

    env.close()