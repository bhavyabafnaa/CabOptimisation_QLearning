from dataclasses import dataclass

@dataclass
class EnvConfig:
    # Transition probabilities (matching the vibe of your diagram)
    p_request_from_D1: float = 0.7  # D1 --move--> R1
    p_move_to_D2_from_D1: float = 0.3  # D1 --move--> D2

    p_terminal_from_D2: float = 1.0  # D2 --move--> TERMINAL (Dn/Rn)
    p_request_from_D2: float = 0.0   # keep simple; set >0 if you want requests while moving

    p_start_ride_on_accept: float = 0.7  # R1 --accept--> R2
    p_fail_accept_go_idle: float = 0.3   # R1 --accept--> D1 (e.g., cancel/no-show)

    p_stay_in_R1_on_reject: float = 0.3  # R1 --reject--> R1 (another request quickly)
    p_go_idle_on_reject: float = 0.7     # R1 --reject--> D1

    p_complete_ride_from_R2: float = 1.0 # R2 --move--> TERMINAL

    # Episode control
    max_steps: int = 60

    # Reward weights (BALANCED)
    w_sc: float = 80.0    # successful completion reward
    w_de: float = 2.0     # driver engagement positive
    w_wt: float = -1.0    # waiting time penalty per step
    w_dm: float = -2.0    # deadhead miles penalty per step
    w_tt: float = -0.5    # time taken penalty (ride duration steps)

    # Step cost shaping (small nudges)
    idle_wait_increment: float = 1.0
    move_deadhead_increment: float = 1.0
    ride_time_increment: float = 1.0

@dataclass
class TrainConfig:
    episodes: int = 4000
    alpha: float = 0.15
    gamma: float = 0.97

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 2500

    eval_every: int = 500
    eval_episodes: int = 200

    seed: int = 7
    save_q_path: str = "q_table.npy"
    save_metrics_path: str = "train_metrics.json"
    plot_path: str = "training_curve.png"
