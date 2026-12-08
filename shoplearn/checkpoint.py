"""Saving and loading a ``Trainer`` as a JSON checkpoint.

Layout (format version 1)::

    {"format": "shoplearn-checkpoint", "version": 1,
     "sha256": "<hex of the canonical JSON of payload>",
     "payload": {
        "settings": {"fee", "seed", "alpha", "half_life", "epsilon"},
        "days": int,
        "q": 11 x 11 list, null where the order does not fit (that entry is -inf),
        "visits": 11 x 11 list of int,
        "env": InventoryEnv.get_state(),
        "agent_rng": the exploration generator's bit_generator.state}}

Floats are written by ``json`` with ``repr``, which reads back to the same double, so the
table survives bit for bit. ``half_life`` may be infinite and is then written as the string
``"inf"`` to keep the file strict JSON. The checksum catches a truncated or edited file that
still happens to parse.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn.errors import ShoplearnError
from shoplearn.trainer import Settings, Trainer

FORMAT = "shoplearn-checkpoint"
VERSION = 1


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _encode_half_life(value: float) -> float | str:
    return "inf" if math.isinf(value) else value


def _decode_half_life(value: Any) -> float:
    if value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"half_life must be a number or 'inf', got {value!r}")
    return float(value)


def to_payload(trainer: Trainer) -> dict[str, Any]:
    """Everything needed to continue, as plain JSON values."""
    s = trainer.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": _encode_half_life(s.half_life), "epsilon": s.epsilon},
        "days": trainer.days,
        "q": [[float(x) if legal else None for x, legal in zip(row, mrow)]
              for row, mrow in zip(trainer.q, trainer.mask)],
        "visits": [[int(x) for x in row] for row in trainer.visits],
        "env": trainer.env.get_state(),
        "agent_rng": trainer.agent_rng.bit_generator.state,
    }


def save(trainer: Trainer, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint atomically: a crash mid-write leaves the old file intact.

    Raises:
        ShoplearnError: If the file cannot be written.
    """
    payload = to_payload(trainer)
    document = {"format": FORMAT, "version": VERSION,
                "sha256": hashlib.sha256(_canonical(payload)).hexdigest(), "payload": payload}
    text = json.dumps(document, allow_nan=False, indent=1)
    target = Path(path)
    try:
        fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp",
                                   dir=target.parent)
    except OSError as exc:
        raise ShoplearnError(f"cannot write checkpoint {path}: {exc.strerror or exc}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        Path(tmp).unlink(missing_ok=True)
        raise ShoplearnError(f"cannot write checkpoint {path}: {exc.strerror or exc}") from exc


def load(path: str | os.PathLike[str]) -> Trainer:
    """Read a checkpoint written by ``save``.

    Raises:
        ShoplearnError: If the file is missing, unreadable, damaged, of another format version,
            or describes a state the program could not have saved.
    """
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise ShoplearnError(f"checkpoint {path} does not exist") from None
    except IsADirectoryError:
        raise ShoplearnError(f"checkpoint {path} is a directory, not a file") from None
    except OSError as exc:
        raise ShoplearnError(f"cannot read checkpoint {path}: {exc.strerror or exc}") from None
    try:
        document = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ShoplearnError(f"checkpoint {path} is damaged (not valid JSON: {exc})") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ShoplearnError(f"{path} is not a shoplearn checkpoint")
    version = document.get("version")
    if version != VERSION:
        raise ShoplearnError(f"checkpoint {path} has format version {version!r}; "
                             f"this program reads version {VERSION}")
    payload = document.get("payload")
    if not isinstance(payload, dict):
        raise ShoplearnError(f"checkpoint {path} is damaged (no payload)")
    try:
        if hashlib.sha256(_canonical(payload)).hexdigest() != document.get("sha256"):
            raise ShoplearnError(f"checkpoint {path} is damaged (checksum does not match)")
        return from_payload(payload)
    except ShoplearnError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        raise ShoplearnError(f"checkpoint {path} is damaged ({exc})") from None


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite number {name}")


def _int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    return value


def from_payload(payload: dict[str, Any]) -> Trainer:
    """Rebuild a ``Trainer`` from ``to_payload``'s output, validating every field."""
    raw = payload["settings"]
    settings = Settings(fee=_int(raw["fee"], "fee"), seed=_int(raw["seed"], "seed"),
                        alpha=float(raw["alpha"]), half_life=_decode_half_life(raw["half_life"]),
                        epsilon=float(raw["epsilon"]))
    trainer = Trainer(settings)
    mask = trainer.mask

    days = _int(payload["days"], "days")
    if days < 0:
        raise ValueError("days must not be negative")

    q_rows = payload["q"]
    if len(q_rows) != mask.shape[0] or any(len(r) != mask.shape[1] for r in q_rows):
        raise ValueError(f"q must be {mask.shape[0]} x {mask.shape[1]}")
    q = np.full(mask.shape, -np.inf)
    for s, row in enumerate(q_rows):
        for a, value in enumerate(row):
            if mask[s, a]:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"q[{s}][{a}] must be a number")
                q[s, a] = float(value)
            elif value is not None:
                raise ValueError(f"q[{s}][{a}] is an order that does not fit and must be null")

    visits = np.array([[_int(v, "visits") for v in row] for row in payload["visits"]],
                      dtype=float)
    if visits.shape != mask.shape or (visits < 0).any() or visits[~mask].any():
        raise ValueError("visits must be 11 x 11, non-negative, zero where orders do not fit")
    if int(visits.sum()) != days:
        raise ValueError("visits do not add up to the number of days trained")

    env_state = payload["env"]
    if env_state.get("stock") is None or env_state.get("rng") is None:
        raise ValueError("the saved shop was never started")
    if env_state["day"] != days % trainer.params.horizon:
        raise ValueError("the day of the episode does not match the number of days trained")
    trainer.env.set_state(env_state)  # raises ValueError on anything malformed

    rng_state = payload["agent_rng"]
    if rng_state.get("bit_generator") != "PCG64":
        raise ValueError("agent_rng is not a PCG64 state")
    trainer.agent_rng.bit_generator.state = rng_state

    trainer.q, trainer.visits, trainer.days = q, visits, days
    return trainer
