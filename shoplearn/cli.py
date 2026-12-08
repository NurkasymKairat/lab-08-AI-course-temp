"""``python -m shoplearn {train, evaluate, compare}``.

Every expected problem becomes a ``ShoplearnError`` (exit 1) or an argparse error (exit 2),
printed as one line on standard error. Set ``SHOPLEARN_DEBUG=1`` to see tracebacks instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn import GAMMA, __version__, checkpoint
from shoplearn.errors import ShoplearnError
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Settings,
                               Trainer)

# --- argument types: each raises ArgumentTypeError with the allowed range --------------------


def _integer(text: str, minimum: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < minimum:
        raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {value}")
    return value


def non_negative_int(text: str) -> int:
    return _integer(text, 0)


def positive_int(text: str) -> int:
    return _integer(text, 1)


def at_least_two(text: str) -> int:
    return _integer(text, 2)


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def alpha_value(text: str) -> float:
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_value(text: str) -> float:
    value = _number(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def epsilon_value(text: str) -> float:
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


# --- parser -----------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 07 shop, with checkpoints that resume exactly.")
    parser.add_argument("--version", action="version", version=f"shoplearn {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    train = sub.add_parser("train", help="train (or continue training) and save a checkpoint")
    train.add_argument("--fee", type=non_negative_int, required=True,
                       help="delivery fee (order_fixed_cost), integer >= 0")
    train.add_argument("--days", type=positive_int, required=True,
                       help="days to train in this run, integer >= 1")
    train.add_argument("--seed", type=non_negative_int, required=True,
                       help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    train.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    train.add_argument("--alpha", type=alpha_value,
                       help=f"first step size in (0, 1] (default {DEFAULT_ALPHA})")
    train.add_argument("--half-life", type=half_life_value, dest="half_life",
                       help=f"step-size half-life in visits, > 0 or inf "
                            f"(default {DEFAULT_HALF_LIFE:g})")
    train.add_argument("--epsilon", type=epsilon_value,
                       help=f"exploration in [0, 1] (default {DEFAULT_EPSILON})")
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    evaluate.add_argument("file", metavar="FILE")
    evaluate.set_defaults(func=cmd_evaluate)

    compare = sub.add_parser("compare", help="run the three routes of Lab 07")
    compare.add_argument("--fee", type=non_negative_int, required=True)
    compare.add_argument("--days", type=positive_int, required=True,
                         help="days of experience for Q-learning")
    compare.add_argument("--n-seeds", type=at_least_two, required=True, dest="n_seeds",
                         help="seeds 0 .. K-1, K >= 2")
    compare.set_defaults(func=cmd_compare)
    return parser


# --- commands ---------------------------------------------------------------------------------


def _resumed(args: argparse.Namespace) -> Trainer:
    trainer = checkpoint.load(args.resume)
    saved = trainer.settings
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    wrong = [f"--{name} {given[name]:g} but the checkpoint has {stored[name]:g}"
             for name in given if given[name] is not None and given[name] != stored[name]]
    if wrong:
        raise ShoplearnError(f"resume settings do not match {args.resume}: " + "; ".join(wrong))
    return trainer


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume is not None:
        trainer = _resumed(args)
    else:
        trainer = Trainer(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    trainer.train(args.days)
    checkpoint.save(trainer, args.out)
    print(f"trained {args.days} days (total {trainer.days}) -> {args.out}", file=sys.stderr)
    return 0


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of the table defined by the lab contract."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluation(trainer: Trainer) -> dict[str, Any]:
    params = trainer.params
    policy = trainer.greedy()
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    s = trainer.settings
    return {
        "days_trained": trainer.days, "fee": s.fee, "seed": s.seed,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_rule": core.describe_policy(policy),
        "q_sha256": q_sha256(trainer.q),
        "alpha": s.alpha, "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon, "gamma": GAMMA,
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    print(json.dumps(evaluation(checkpoint.load(args.file)), allow_nan=False))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    params = core.ShopParams(order_fixed_cost=args.fee)
    result = core.compare_strategies(
        params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy, update=q_update,
        q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    # Wall-clock seconds are left out so that the same command prints the same object.
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"} for row in result.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": result.optimum, "routes": routes}, allow_nan=False))
    return 0


# --- entry point ------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)  # exits with code 2 and a usage line on bad input
    try:
        return args.func(args)
    except ShoplearnError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoplearn: interrupted; no checkpoint written", file=sys.stderr)
        return 130
    except Exception as exc:  # last line of defence: never show a traceback to the user
        if os.environ.get("SHOPLEARN_DEBUG"):
            raise
        print(f"shoplearn: internal error: {type(exc).__name__}: {exc} "
              f"(set SHOPLEARN_DEBUG=1 for details)", file=sys.stderr)
        return 1
