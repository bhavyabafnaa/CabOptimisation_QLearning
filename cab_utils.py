from __future__ import annotations
import json
import numpy as np

def linear_epsilon(step: int, eps_start: float, eps_end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return float(eps_end)
    frac = step / max(1, decay_steps)
    return float(eps_start + frac * (eps_end - eps_start))

def save_json(path: str, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_q(path: str) -> np.ndarray:
    return np.load(path)

def save_q(path: str, Q: np.ndarray):
    np.save(path, Q)
