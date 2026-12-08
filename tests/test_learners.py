"""The Lab 07 functions against the supplied checks and against the exact model."""

import numpy as np

import lab08_core as core
from shoplearn import GAMMA
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_bellman_check():
    core.check_bellman_backup(bellman_backup)


def test_supplied_bellman_check_with_delivery_fee():
    core.check_bellman_backup(bellman_backup, core.ShopParams(order_fixed_cost=200))


def test_supplied_q_learning_check():
    core.check_q_learning(epsilon_greedy, q_update)


def test_value_iteration_beats_every_order_up_to_level():
    params = core.ShopParams(order_fixed_cost=200)
    best = core.run_value_iteration(params, GAMMA, bellman_backup).score
    for level in range(params.n_states):
        policy = core.order_up_to_policy(params, level)
        assert core.score_policy(params, policy, GAMMA) <= best + 1e-6


def test_epsilon_greedy_never_picks_an_illegal_order_even_if_it_looks_best():
    params = core.ShopParams()
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = 1e9  # illegal entries hold a huge value: must still be ignored
    rng = np.random.default_rng(1)
    for state in range(params.n_states):
        assert mask[state, epsilon_greedy(q, state, 0.0, mask, rng)]
