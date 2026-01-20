from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from config import EnvConfig, TrainConfig
from env_cab_mdp import CabBookingMDPEnv, ACTION_NAMES, STATE_NAMES
from agent_qlearning import QLearningAgent
from cab_utils import linear_epsilon, save_json, save_q

def run_episode(env: CabBookingMDPEnv, agent: QLearningAgent, epsilon: float, train: bool = True):
    obs, info = env.reset()
    total_r = 0.0
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        s = int(obs)
        mask = env.valid_actions_mask()
        a = agent.act_epsilon_greedy(s, mask, epsilon)

        obs_next, r, terminated, truncated, info_next = env.step(a)
        s_next = int(obs_next)

        if train:
            next_mask = env.valid_actions_mask()
            agent.update(s, a, r, s_next, (terminated or truncated), next_mask)

        total_r += float(r)
        steps += 1
        obs = obs_next

    return total_r, steps, info

def evaluate(env: CabBookingMDPEnv, agent: QLearningAgent, episodes: int = 200):
    rewards = []
    stats = {"avg_wt": [], "avg_dm": [], "avg_tt": [], "avg_de": []}
    for _ in range(episodes):
        r, _, info = run_episode(env, agent, epsilon=0.0, train=False)
        rewards.append(r)
        stats["avg_wt"].append(info["wt"])
        stats["avg_dm"].append(info["dm"])
        stats["avg_tt"].append(info["tt"])
        stats["avg_de"].append(info["de"])

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_wt": float(np.mean(stats["avg_wt"])),
        "mean_dm": float(np.mean(stats["avg_dm"])),
        "mean_tt": float(np.mean(stats["avg_tt"])),
        "mean_de": float(np.mean(stats["avg_de"])),
    }

def main():
    env_cfg = EnvConfig()
    train_cfg = TrainConfig()

    env = CabBookingMDPEnv(env_cfg, seed=train_cfg.seed)
    agent = QLearningAgent(env.n_states, env.n_actions, alpha=train_cfg.alpha, gamma=train_cfg.gamma, seed=train_cfg.seed)

    episode_rewards = []
    eval_history = []

    global_step = 0
    for ep in range(1, train_cfg.episodes + 1):
        eps = linear_epsilon(global_step, train_cfg.eps_start, train_cfg.eps_end, train_cfg.eps_decay_steps)
        r, steps, last_info = run_episode(env, agent, epsilon=eps, train=True)
        episode_rewards.append(r)
        global_step += steps

        if ep % train_cfg.eval_every == 0 or ep == 1:
            eval_env = CabBookingMDPEnv(env_cfg, seed=train_cfg.seed + 123)  # separate rng
            metrics = evaluate(eval_env, agent, episodes=train_cfg.eval_episodes)
            metrics["episode"] = ep
            metrics["epsilon"] = eps
            eval_history.append(metrics)

            print(f"[EP {ep:4d}] eps={eps:.3f}  "
                  f"train_r(mean last 100)={np.mean(episode_rewards[-100:]):.2f}  "
                  f"eval_mean_r={metrics['mean_reward']:.2f}  "
                  f"wt={metrics['mean_wt']:.2f} dm={metrics['mean_dm']:.2f} tt={metrics['mean_tt']:.2f} de={metrics['mean_de']:.2f}")

    # Save Q-table
    save_q(train_cfg.save_q_path, agent.Q)

    # Save metrics
    save_json(train_cfg.save_metrics_path, {
        "env_config": env_cfg.__dict__,
        "train_config": train_cfg.__dict__,
        "episode_rewards": episode_rewards,
        "eval_history": eval_history,
    })

    # Plot training curve
    plt.figure()
    plt.plot(episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Training Reward Curve")
    plt.tight_layout()
    plt.savefig(train_cfg.plot_path, dpi=160)

    # Print learned greedy policy
    pi = agent.policy(lambda s: env.valid_actions_mask(s))
    print("\nLearned greedy policy:")
    for s, a in pi.items():
        print(f"  {STATE_NAMES[s]:>9s} -> {ACTION_NAMES[a]}")

    print(f"\nSaved: {train_cfg.save_q_path}, {train_cfg.save_metrics_path}, {train_cfg.plot_path}")

if __name__ == "__main__":
    main()
