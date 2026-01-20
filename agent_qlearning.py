from __future__ import annotations
import numpy as np

class QLearningAgent:
    def __init__(self, n_states: int, n_actions: int, alpha: float, gamma: float, seed: int = 0):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)

        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

    def act_epsilon_greedy(self, s: int, valid_mask: np.ndarray, epsilon: float) -> int:
        assert valid_mask.shape == (self.n_actions,)
        valid_actions = np.where(valid_mask == 1)[0]
        if len(valid_actions) == 0:
            return 0

        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid_actions))

        # greedy among valid actions only
        q = self.Q[s].copy()
        q[valid_mask == 0] = -1e18
        return int(np.argmax(q))

    def update(self, s: int, a: int, r: float, s_next: int, done: bool, next_valid_mask: np.ndarray):
        q_sa = self.Q[s, a]

        if done:
            target = r
        else:
            q_next = self.Q[s_next].copy()
            q_next[next_valid_mask == 0] = -1e18
            target = r + self.gamma * float(np.max(q_next))

        self.Q[s, a] = q_sa + self.alpha * (target - q_sa)

    def policy(self, valid_mask_fn):
        """
        Returns a greedy policy mapping state -> best_action
        """
        pi = {}
        for s in range(self.n_states):
            mask = valid_mask_fn(s)
            q = self.Q[s].copy()
            q[mask == 0] = -1e18
            pi[s] = int(np.argmax(q))
        return pi
