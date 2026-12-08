"""The three functions brought from Lab 07, with the signatures ``lab08_core`` expects."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead of value iteration.

    ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``; orders that do not fit get
    ``-inf`` so that a max over a row never picks them.

    Args:
        p_next: ``P`` of shape ``(actions, states, states)``.
        reward: ``R`` of shape ``(states, actions)``.
        mask: ``(states, actions)``, True where the order fits.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    return np.where(mask, reward + gamma * expected_next, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best one.

    Always draws exactly one ``rng.random()`` first (and one ``rng.choice`` when exploring),
    so the random stream is consumed the same way whatever ``epsilon`` is. Ties among the best
    orders go to the smaller order (``argmax`` returns the first).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(np.argmax(np.where(mask[state], q[state], -np.inf)))


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Q-learning update of ``q[state, action]`` in place.

    The target bootstraps from the best legal order of ``next_state``. The shop has no
    terminal state, so there is never a zero future here.
    """
    best_next = float(np.max(q[next_state][mask[next_state]]))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
