"""Q-learning that can stop after any day and continue later as if it had never stopped.

The loop is ``lab08_core.run_q_learning`` cut in two: ``Trainer.__init__`` is everything before
the ``for`` loop, ``Trainer.train(n)`` is ``n`` turns of the loop. Everything the loop reads
between two turns lives on the ``Trainer``, so saving those fields and loading them back gives
the same next turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import lab08_core as core
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines one training run. Two sessions of one run must share all of it."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        if not isinstance(self.fee, int) or isinstance(self.fee, bool) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if math.isnan(self.half_life) or not self.half_life > 0.0:
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> core.ShopParams:
        """The shop this run trains in."""
        return core.ShopParams(order_fixed_cost=self.fee)


class Trainer:
    """The state of one Q-learning run between two days.

    Attributes:
        settings: The run's settings.
        days: Days trained so far, over all sessions.
        q: The table, ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: How often each (state, action) pair has been updated (sets the step size).
        env: The shop, including its demand generator and the day of the current episode.
        agent_rng: The agent's exploration generator.
    """

    def __init__(self, settings: Settings) -> None:
        """A fresh run: exactly the set-up lines of ``run_q_learning``."""
        self.settings = settings
        self.params = settings.params
        self.mask = core.legal_mask(self.params)
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.agent_rng = np.random.default_rng(agent_seed)
        self.env = core.InventoryEnv(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.env.reset(seed=env_seed)
        self.days = 0

    @property
    def state(self) -> int:
        """Stock on the shelf this morning.

        In ``run_q_learning`` the loop variable ``state`` is always the environment's stock
        (it is set from ``step`` or ``reset``), so it is read from the shop, not stored twice.
        """
        stock = self.env.get_state()["stock"]
        assert stock is not None, "the shop is reset in __init__"
        return int(stock)

    def train(self, n_days: int) -> None:
        """Live ``n_days`` more days in the shop: the body of ``run_q_learning``'s loop."""
        if n_days < 0:
            raise ValueError("n_days must not be negative")
        s = self.settings
        state = self.state
        for _ in range(n_days):
            action = int(epsilon_greedy(self.q, state, s.epsilon, self.mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[state, action] / s.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, self.mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()  # seed=None keeps the demand stream going
            self.days += 1

    def greedy(self) -> core.TablePolicy:
        """The greedy policy of the table (ties go to the smaller order)."""
        return core.greedy_policy(self.q, self.mask, "Q-learning")
