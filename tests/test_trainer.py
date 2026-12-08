"""The trainer reproduces run_q_learning, and splitting a run changes nothing."""

import math

import pytest

from conftest import reference_q, same_bits
from shoplearn.trainer import Settings, Trainer


@pytest.mark.parametrize("days", [1, 99, 100, 101, 250, 1000])
def test_one_session_matches_run_q_learning(days):
    trainer = Trainer(Settings(fee=200, seed=3))
    trainer.train(days)
    assert same_bits(trainer.q, reference_q(200, 3, days))


@pytest.mark.parametrize("alpha,half_life,epsilon", [
    (1.0, math.inf, 0.0), (0.1, 5.0, 1.0), (0.5, 50.0, 0.2), (0.3, 0.5, 0.05)])
def test_matches_run_q_learning_for_other_settings(alpha, half_life, epsilon):
    trainer = Trainer(Settings(fee=0, seed=11, alpha=alpha, half_life=half_life,
                               epsilon=epsilon))
    trainer.train(437)
    assert same_bits(trainer.q, reference_q(0, 11, 437, alpha, half_life, epsilon))


@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 100), (37, 263), (100, 1), (0, 50)])
def test_two_calls_equal_one_call(a, b):
    split = Trainer(Settings(fee=150, seed=7))
    split.train(a)
    split.train(b)
    whole = Trainer(Settings(fee=150, seed=7))
    whole.train(a + b)
    assert split.days == whole.days == a + b
    assert same_bits(split.q, whole.q)


def test_settings_reject_values_outside_the_contract():
    for bad in [dict(fee=-1), dict(seed=-1), dict(alpha=0.0), dict(alpha=1.01),
                dict(half_life=0.0), dict(half_life=math.nan), dict(epsilon=-0.1),
                dict(epsilon=1.5)]:
        with pytest.raises(ValueError):
            Settings(**{"fee": 0, "seed": 0, **bad})
