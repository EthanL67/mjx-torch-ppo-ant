import torch
import torch.nn as nn
from torch.distributions import Normal


# ---------------------------------------------------------
# 1. The Critic (Value Network)
# ---------------------------------------------------------
class Critic(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        # The Critic looks at the state and outputs a single number:
        # "How good is this exact physical pose?" (The Value)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),  # Tanh is standard for continuous control PPO
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------
# 2. The Actor (Policy Network)
# ---------------------------------------------------------
class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()

        # The neural network calculates the Mean (the target torque for each motor)
        self.mean_net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, action_dim)
        )

        # We define the Standard Deviation (exploration variance) as a standalone
        # learnable parameter, completely independent of the current state.
        # Starting it at 0.0 in log-space means the initial std deviation is 1.0 (e^0 = 1)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, x):
        # 1. Calculate the mean torque for the 8 motors
        action_mean = self.mean_net(x)

        # 2. Expand the standard deviation parameter to match the batch size
        action_log_std = self.log_std.expand_as(action_mean)
        action_std = torch.exp(action_log_std)

        # 3. Create a Normal distribution using the mean and std
        distribution = Normal(action_mean, action_std)

        return distribution