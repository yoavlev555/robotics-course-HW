"""Train a REINFORCE policy on Swimmer-v5 and save its log and checkpoints."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from agent import Policy, collect_batch

# ==================== 1. Settings ====================

EPISODES_PER_UPDATE = 10
MAX_EPISODE_STEPS = 1000
POLICY_LR = 0.003
MAX_GRAD_NORM = 10.0

OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "build" / "hw04"
LOG_FIELDS = ["method", "seed", "update", "episode", "env_steps",
              "length", "return", "elapsed_seconds"]


# ==================== 2. Randomness ====================

def seed_everything(seed):
    """Fix all random sources and return the generator used to sample actions."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # controls the initial policy weights
    # Separate stream: creating more networks later cannot change the actions.
    return torch.Generator().manual_seed(seed)


def training_reset_seeds(seed, first_episode):
    """Reset seeds of one batch; they never overlap the evaluation seeds."""
    base = 1_000_000 * (seed + 1)
    return [base + first_episode + i for i in range(EPISODES_PER_UPDATE)]


# ==================== 3. Loss and update ====================

def policy_loss(policy, batch):
    """Mean over episodes of -sum_t log pi(a_t | s_t) * G_t."""
    episode_losses = []
    for episode in batch:
        log_probs = policy.log_prob(episode["obs"], episode["raw_actions"])
        episode_losses.append(-(log_probs * episode["returns"]).sum())
    return torch.stack(episode_losses).mean()


def update_policy(policy, optimizer, batch):
    """Do ONE gradient step on a fresh batch; return the loss and gradient norm."""
    loss = policy_loss(policy, batch)
    optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), grad_norm.item()


# ==================== 4. Training loop ====================

def train(seed, total_steps, output_dir):
    """Collect, update and log until the step budget is used."""
    torch.set_num_threads(1)  # faster for such a small network
    generator = seed_everything(seed)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=POLICY_LR)
    env = gym.make("Swimmer-v5")

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), output_dir / "policy_initial.pt")

    env_steps, episode_count, update = 0, 0, 0
    start = time.time()
    with open(output_dir / "log.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
        writer.writeheader()

        while env_steps < total_steps:
            # The policy stays fixed while the whole batch is collected.
            batch = collect_batch(
                env, policy, generator, training_reset_seeds(seed, episode_count))
            loss, grad_norm = update_policy(policy, optimizer, batch)
            update += 1

            for episode in batch:
                env_steps += episode["length"]
                episode_count += 1
                writer.writerow({
                    "method": "reinforce", "seed": seed, "update": update,
                    "episode": episode_count, "env_steps": env_steps,
                    "length": episode["length"], "return": episode["total_reward"],
                    "elapsed_seconds": round(time.time() - start, 2),
                })
            file.flush()

            mean_return = np.mean([episode["total_reward"] for episode in batch])
            print(f"update {update:3d} | steps {env_steps:7d} | "
                  f"mean return {mean_return:7.2f} | loss {loss:9.1f} | "
                  f"grad norm {grad_norm:7.1f}")

    env.close()
    torch.save(policy.state_dict(), output_dir / "policy_final.pt")
    return time.time() - start


# ==================== 5. Command line ====================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--pilot", action="store_true",
                        help="mark a debugging run, kept apart from the required runs")
    args = parser.parse_args()

    batch_steps = EPISODES_PER_UPDATE * MAX_EPISODE_STEPS
    if args.steps <= 0 or args.steps % batch_steps != 0:
        parser.error(f"--steps must be a positive multiple of {batch_steps}")

    prefix = "pilot_" if args.pilot else ""
    output_dir = OUTPUT_ROOT / f"{prefix}reinforce_seed{args.seed}"
    seconds = train(args.seed, args.steps, output_dir)

    config = {
        "method": "reinforce", "seed": args.seed, "total_steps": args.steps,
        "pilot": args.pilot, "gamma": 1.0,
        "episodes_per_update": EPISODES_PER_UPDATE,
        "policy_lr": POLICY_LR, "max_grad_norm": MAX_GRAD_NORM,
        "torch_threads": 1, "training_seconds": round(seconds, 1),
        "torch": torch.__version__, "gymnasium": gym.__version__,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved to {output_dir} ({seconds:.0f} seconds)")


if __name__ == "__main__":
    main()