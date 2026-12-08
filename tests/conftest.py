"""Shared helpers."""

import numpy as np

import lab08_core as core
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


def reference_q(fee: int, seed: int, days: int, alpha: float = 0.5,
                half_life: float = 50.0, epsilon: float = 0.2) -> np.ndarray:
    """The table ``lab08_core.run_q_learning`` builds, captured from inside its loop.

    ``run_q_learning`` returns only the greedy policy, so the update function is wrapped to keep
    a reference to the table it is given.
    """
    seen: dict[str, np.ndarray] = {}

    def capturing_update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(core.ShopParams(order_fixed_cost=fee), GAMMA, days, seed,
                        epsilon_greedy, capturing_update, alpha, half_life, epsilon)
    return seen["q"].copy()


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal bit for bit (``-inf`` included)."""
    return a.shape == b.shape and a.astype("<f8").tobytes() == b.astype("<f8").tobytes()
