"""REINFORCE building blocks: returns, policy, and episode collection."""
import math

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OBS_SIZE = 8
ACTION_SIZE = 2


# ==================== 1. Returns ====================

def reward_to_go(rewards, gamma=1.0):
    """Return G_t for every step t of ONE episode."""
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    # Go backwards, so G_{t+1} is already known when computing G_t.
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


# ==================== 2. Policy ====================

def make_network(output_size):
    """Two hidden layers of 32 units, as suggested in the instructions."""
    return nn.Sequential(
        nn.Linear(OBS_SIZE, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, output_size),
    )


class Policy(nn.Module):
    """Stochastic policy: u ~ Normal(mean(s), std), executed action a = tanh(u)."""

    def __init__(self):
        super().__init__()
        self.mean_net = make_network(ACTION_SIZE)
        self.log_std = nn.Parameter(torch.full((ACTION_SIZE,), -0.5))

        # Start with means close to zero, so no joint is pushed to its limit.
        for layer in self.mean_net:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.mean_net[-1].weight.mul_(0.01)

    def forward(self, obs):
        """Return the mean and standard deviation of the Gaussian."""
        mean = self.mean_net(obs)
        std = self.log_std.clamp(-5, 1).exp()
        return mean, std

    @torch.no_grad()
    def sample(self, obs, generator):
        """Draw u from the Gaussian and return (u, tanh(u))."""
        mean, std = self(obs)
        noise = torch.randn(mean.shape, generator=generator)
        u = mean + std * noise
        return u, torch.tanh(u)

    def log_prob(self, obs, u):
        """Log density of the executed action tanh(u): one number per step."""
        mean, std = self(obs)
        gaussian = -0.5 * ((u - mean) / std) ** 2 - std.log() - 0.5 * math.log(2 * math.pi)
        # Change of variables: log(1 - tanh(u)^2), in a numerically stable form.
        correction = 2 * (math.log(2) - u - F.softplus(-2 * u))
        # The two action components are independent, so their logs are summed.
        return (gaussian - correction).sum(dim=-1)


# ==================== 3. Episode collection ====================

def collect_episode(env, policy, generator, reset_seed):
    """Run one full episode without learning and return its data."""
    obs, _ = env.reset(seed=reset_seed)
    observations, raw_actions, rewards = [], [], []
    done = False

    while not done:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        u, action = policy.sample(obs_tensor, generator)
        next_obs, reward, terminated, truncated, _ = env.step(action.numpy())

        # Store the observation the action was based on, not the next one.
        observations.append(obs_tensor)
        raw_actions.append(u)
        rewards.append(float(reward))

        obs = next_obs
        done = terminated or truncated

    return {
        "obs": torch.stack(observations),
        "raw_actions": torch.stack(raw_actions),
        "returns": torch.from_numpy(reward_to_go(rewards)),
        "total_reward": sum(rewards),
        "length": len(rewards),
    }


def collect_batch(env, policy, generator, reset_seeds):
    """Collect one episode per reset seed, all with the same policy."""
    return [collect_episode(env, policy, generator, seed) for seed in reset_seeds]


# ==================== 4. Checks ====================

def run_checks():
    """Small checks to run before training."""
    # Returns: compare with values computed by hand.
    assert np.allclose(reward_to_go([1, 2, 3]), [6, 5, 3])
    assert np.allclose(reward_to_go([1, 2, 3], gamma=0.5), [2.75, 3.5, 3])

    torch.manual_seed(0)
    policy = Policy()
    generator = torch.Generator().manual_seed(0)

    # Log probability: compare our formula with PyTorch's own distributions.
    obs = torch.randn(5, OBS_SIZE)
    u, action = policy.sample(obs, generator)
    mean, std = policy(obs)
    reference = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(mean, std), torch.distributions.TanhTransform())
    assert torch.allclose(
        policy.log_prob(obs, u), reference.log_prob(action).sum(-1), atol=1e-3)

    # One real episode: shapes, action bounds and return.
    env = gym.make("Swimmer-v5")
    episode = collect_episode(env, policy, generator, reset_seed=0)
    env.close()
    assert episode["obs"].shape == (1000, OBS_SIZE)
    assert torch.tanh(episode["raw_actions"]).abs().max() <= 1
    assert policy.log_prob(episode["obs"], episode["raw_actions"]).shape == (1000,)
    assert np.isclose(episode["returns"][0].item(), episode["total_reward"], atol=1e-2)

    print(f"episode length: {episode['length']}, return: {episode['total_reward']:.3f}")
    print("PASS")


if __name__ == "__main__":
    run_checks()
