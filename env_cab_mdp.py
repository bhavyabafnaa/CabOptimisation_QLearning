from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from config import EnvConfig

class States:
    D1 = 0   # idle/wait
    D2 = 1   # moving/repositioning
    R1 = 2   # request decision
    R2 = 3   # ride active
    T  = 4   # terminal (Dn/Rn)

class Actions:
    IDLE   = 0
    MOVE   = 1
    ACCEPT = 2
    REJECT = 3

ACTION_NAMES = {
    Actions.IDLE: "idle",
    Actions.MOVE: "move",
    Actions.ACCEPT: "accept",
    Actions.REJECT: "reject",
}

STATE_NAMES = {
    States.D1: "D1",
    States.D2: "D2",
    States.R1: "R1",
    States.R2: "R2",
    States.T:  "TERMINAL",
}

@dataclass
class CabMDPObs:
    state: int
    wt: float
    dm: float
    tt: float
    de: float

class CabBookingMDPEnv:
    """
    A Gym-like environment:
      obs: integer state (0..4) by default, plus metrics in info
      step returns: obs, reward, terminated, truncated, info
    """

    def __init__(self, cfg: EnvConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._seed = seed
        self.reset()

    @property
    def n_states(self) -> int:
        return 5

    @property
    def n_actions(self) -> int:
        return 4

    def seed(self, seed: int):
        self._seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.steps = 0
        self.state = States.D1

        # metrics
        self.wt = 0.0  # waiting time
        self.dm = 0.0  # deadhead miles
        self.tt = 0.0  # time taken (ride time)
        self.de = 0.0  # engagement

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def valid_actions_mask(self, state: int | None = None) -> np.ndarray:
        s = self.state if state is None else state
        mask = np.zeros(self.n_actions, dtype=np.int8)

        if s in (States.D1, States.D2):
            mask[Actions.IDLE] = 1
            mask[Actions.MOVE] = 1
        elif s == States.R1:
            mask[Actions.ACCEPT] = 1
            mask[Actions.REJECT] = 1
        elif s == States.R2:
            mask[Actions.MOVE] = 1  # "move" means continue/complete ride step
        else:
            # terminal: no-op not needed; but allow idle to be safe
            mask[Actions.IDLE] = 1

        return mask

    def step(self, action: int):
        self.steps += 1
        terminated = False
        truncated = False

        # If invalid action, penalize and treat as IDLE
        if self.valid_actions_mask()[action] == 0:
            reward = -10.0
            action = Actions.IDLE
        else:
            reward = 0.0

        # State transition + metric update
        if self.state == States.D1:
            reward += self._step_from_D1(action)
        elif self.state == States.D2:
            reward += self._step_from_D2(action)
        elif self.state == States.R1:
            reward += self._step_from_R1(action)
        elif self.state == States.R2:
            reward += self._step_from_R2(action)
        elif self.state == States.T:
            terminated = True

        # terminal check
        if self.state == States.T:
            terminated = True

        if self.steps >= self.cfg.max_steps and not terminated:
            truncated = True

        obs = self._get_obs()
        info = self._get_info()
        return obs, reward, terminated, truncated, info

    # ---------------- transitions ----------------

    def _balanced_reward(self, sc: float = 0.0) -> float:
        """
        Balanced shaping: combines sc, wt, dm, tt, de using weights in cfg.
        This returns the incremental reward contribution for the current step.
        """
        return (
            self.cfg.w_sc * sc
            + self.cfg.w_de * self.de_step
            + self.cfg.w_wt * self.wt_step
            + self.cfg.w_dm * self.dm_step
            + self.cfg.w_tt * self.tt_step
        )

    def _clear_step_counters(self):
        self.wt_step = 0.0
        self.dm_step = 0.0
        self.tt_step = 0.0
        self.de_step = 0.0

    def _step_from_D1(self, action: int) -> float:
        self._clear_step_counters()

        if action == Actions.IDLE:
            # Keep waiting
            self.wt_step = self.cfg.idle_wait_increment
            self.wt += self.wt_step
            # engagement doesn't increase if idle
            r = self._balanced_reward(sc=0.0)
            return r

        # MOVE: either get request or reposition into D2
        self.de_step = 1.0
        self.de += self.de_step

        u = self.rng.random()
        if u < self.cfg.p_request_from_D1:
            self.state = States.R1
            # small cost for "searching" time
            self.wt_step = 0.2
            self.wt += self.wt_step
        else:
            self.state = States.D2
            self.dm_step = self.cfg.move_deadhead_increment
            self.dm += self.dm_step
            # moving also consumes time -> mild waiting equivalent
            self.wt_step = 0.2
            self.wt += self.wt_step

        return self._balanced_reward(sc=0.0)

    def _step_from_D2(self, action: int) -> float:
        self._clear_step_counters()

        if action == Actions.IDLE:
            # stopped moving, wait in this zone
            self.wt_step = self.cfg.idle_wait_increment
            self.wt += self.wt_step
            return self._balanced_reward(sc=0.0)

        # MOVE: repositioning step ends episode in your diagram style (D2 -> Dn/Rn)
        self.de_step = 1.0
        self.de += self.de_step

        self.dm_step = self.cfg.move_deadhead_increment
        self.dm += self.dm_step

        self.state = States.T
        return self._balanced_reward(sc=0.0)

    def _step_from_R1(self, action: int) -> float:
        self._clear_step_counters()

        # being at request means you're engaged
        self.de_step = 1.0
        self.de += self.de_step

        if action == Actions.REJECT:
            # rejecting increases wait a bit (missed opportunity)
            self.wt_step = 0.7
            self.wt += self.wt_step

            u = self.rng.random()
            if u < self.cfg.p_stay_in_R1_on_reject:
                self.state = States.R1
            else:
                self.state = States.D1

            return self._balanced_reward(sc=0.0)

        # ACCEPT:
        # costs: pickup time/deadhead before ride starts
        self.dm_step = 0.8
        self.dm += self.dm_step
        self.wt_step = 0.4
        self.wt += self.wt_step

        u = self.rng.random()
        if u < self.cfg.p_start_ride_on_accept:
            self.state = States.R2
            # no success yet, only after completion
            return self._balanced_reward(sc=0.0)
        else:
            # accept failed (cancel/no-show), go back idle with wasted time
            self.state = States.D1
            self.wt_step += 0.8
            self.wt += 0.8
            return self._balanced_reward(sc=0.0)

    def _step_from_R2(self, action: int) -> float:
        self._clear_step_counters()

        # ride consumes time; engagement increases
        self.de_step = 1.0
        self.de += self.de_step

        self.tt_step = self.cfg.ride_time_increment
        self.tt += self.tt_step

        # In this simplified MDP, MOVE means "continue and complete"
        # one step in R2 completes the ride -> terminal
        self.state = States.T
        sc = 1.0
        return self._balanced_reward(sc=sc)

    # ---------------- obs/info ----------------

    def _get_obs(self) -> int:
        # Keep observation minimal for tabular Q-learning.
        return int(self.state)

    def _get_info(self) -> dict:
        return {
            "state_name": STATE_NAMES.get(self.state, str(self.state)),
            "wt": float(self.wt),
            "dm": float(self.dm),
            "tt": float(self.tt),
            "de": float(self.de),
        }
