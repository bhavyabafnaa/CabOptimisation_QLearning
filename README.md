# Cab Booking Management (MDP + Q-Learning)

This project implements a Gym-like MDP environment based on the states in your diagram:

- D1: idle/wait
- D2: moving/repositioning
- R1: request decision (accept/reject)
- R2: ride active
- TERMINAL: end of episode (Dn/Rn)

Actions:
- idle, move, accept, reject

The environment is stochastic (0.7/0.3 style transitions) and uses a balanced reward:
+sc (successful completion)
+de (engagement)
-wt (waiting)
-dm (deadhead miles)
-tt (time taken)

## Setup

```bash
pip install -r requirements.txt
