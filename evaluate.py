from __future__ import annotations
import numpy as np

from config import EnvConfig, TrainConfig
from env_cab_mdp import CabBookingMDPEnv, ACTION_NAMES, STATE_NAMES
from agent_qlearning import QLearningAgent
from cab_utils import load_q

def rollout_once(env: CabBookingMDPEnv, agent: QLearningAgent):
    obs, info = env.reset()
    done = False
    truncated = False
    total_r = 0.0

    trajectory = []
    while not done and not truncated:
        s = int(obs)
        mask = env.valid_actions_mask()
        q = agent.Q[s].copy()
        q[mask == 0] = -1e18
        a = int(np.argmax(q))

        obs2, r, done, truncated, info2 = env.step(a)
        trajectory.append((STATE_NAMES[s], ACTION_NAMES[a], r, info2))
        total_r += float(r)
        obs = obs2

    return total_r, trajectory, info2

def main():
    env_cfg = EnvConfig()
    train_cfg = TrainConfig()

    env = CabBookingMDPEnv(env_cfg, seed=train_cfg.seed + 999)

    agent = QLearningAgent(env.n_states, env.n_actions, alpha=train_cfg.alpha, gamma=train_cfg.gamma, seed=train_cfg.seed)
    agent.Q = load_q(train_cfg.save_q_path)

    total_r, traj, final_info = rollout_once(env, agent)

    print(f"Total reward: {total_r:.2f}")
    print("Trajectory:")
    for (s, a, r, info) in traj:
        print(f"  {s:>9s} --{a:>6s}--> r={r:7.2f} | wt={info['wt']:.2f} dm={info['dm']:.2f} tt={info['tt']:.2f} de={info['de']:.2f}")

    print("\nFinal metrics:", final_info)

if __name__ == "__main__":
    main()
