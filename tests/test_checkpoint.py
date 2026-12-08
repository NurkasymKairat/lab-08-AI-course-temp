"""The part that remembers: save, load, continue, and refuse damaged files."""

import json
import math

import numpy as np
import pytest

import lab08_core as core
from conftest import reference_q, same_bits
from shoplearn import checkpoint
from shoplearn.errors import ShoplearnError
from shoplearn.trainer import Settings, Trainer


def trained(days, **kw):
    t = Trainer(Settings(**{"fee": 200, "seed": 5, **kw}))
    t.train(days)
    return t


@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 100), (100, 1), (37, 263), (250, 750)])
def test_resume_through_the_file_equals_one_session(tmp_path, a, b):
    path = tmp_path / "run.ckpt.json"
    checkpoint.save(trained(a), path)
    resumed = checkpoint.load(path)
    resumed.train(b)
    assert resumed.days == a + b
    assert same_bits(resumed.q, reference_q(200, 5, a + b))


def test_three_sessions_with_infinite_half_life(tmp_path):
    path = tmp_path / "run.ckpt.json"
    kw = dict(alpha=0.3, half_life=math.inf, epsilon=0.1)
    checkpoint.save(trained(40, **kw), path)
    for extra in (160, 55):
        t = checkpoint.load(path)
        t.train(extra)
        checkpoint.save(t, path)
    final = checkpoint.load(path)
    assert final.settings.half_life == math.inf
    assert same_bits(final.q, reference_q(200, 5, 255, 0.3, math.inf, 0.1))


def test_round_trip_restores_every_field(tmp_path):
    path = tmp_path / "run.ckpt.json"
    original = trained(321)
    checkpoint.save(original, path)
    back = checkpoint.load(path)
    assert back.settings == original.settings and back.days == 321
    assert same_bits(back.q, original.q)
    assert np.array_equal(back.visits, original.visits)
    assert back.env.get_state() == original.env.get_state()
    assert back.agent_rng.bit_generator.state == original.agent_rng.bit_generator.state


def test_resume_does_not_replay_earlier_days(tmp_path, monkeypatch):
    path = tmp_path / "run.ckpt.json"
    checkpoint.save(trained(5000), path)
    calls = {"n": 0}
    real_step = core.InventoryEnv.step

    def counting_step(self, action):
        calls["n"] += 1
        return real_step(self, action)

    monkeypatch.setattr(core.InventoryEnv, "step", counting_step)
    t = checkpoint.load(path)
    t.train(10)
    assert calls["n"] == 10


def test_file_is_strict_json(tmp_path):
    path = tmp_path / "run.ckpt.json"
    checkpoint.save(trained(10, half_life=math.inf), path)
    json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(f"non-strict {c}"))


# --- damaged and foreign files -----------------------------------------------------------


@pytest.fixture
def good(tmp_path):
    path = tmp_path / "good.ckpt.json"
    checkpoint.save(trained(150), path)
    return path


def expect_refused(path, fragment):
    with pytest.raises(ShoplearnError) as info:
        checkpoint.load(path)
    assert fragment in str(info.value)


def test_missing_file(tmp_path):
    expect_refused(tmp_path / "nope.json", "does not exist")


def test_directory_instead_of_file(tmp_path):
    expect_refused(tmp_path, "directory")


@pytest.mark.parametrize("keep", [0, 1, 0.5, 0.99])
def test_truncated_file(good, keep):
    data = good.read_bytes()
    good.write_bytes(data[: int(len(data) * keep)] if keep < 1 else data[:-1])
    expect_refused(good, "damaged")


def test_binary_garbage(good):
    good.write_bytes(bytes(range(256)))
    expect_refused(good, "damaged")


def test_other_json_file(good):
    good.write_text('{"hello": "world"}')
    expect_refused(good, "not a shoplearn checkpoint")


def test_unknown_format_version(good):
    doc = json.loads(good.read_text())
    doc["version"] = 2
    good.write_text(json.dumps(doc))
    expect_refused(good, "format version 2")


def test_edited_value_fails_the_checksum(good):
    doc = json.loads(good.read_text())
    doc["payload"]["q"][0][0] += 1.0
    good.write_text(json.dumps(doc))
    expect_refused(good, "checksum")


def test_consistent_but_impossible_payload_is_refused(good):
    """A payload rewritten with a matching checksum must still make sense."""
    doc = json.loads(good.read_text())
    doc["payload"]["days"] = 151  # visits add up to 150
    doc["sha256"] = checkpoint.hashlib.sha256(checkpoint._canonical(doc["payload"])).hexdigest()
    good.write_text(json.dumps(doc))
    expect_refused(good, "damaged")


def test_save_into_missing_directory_fails_cleanly(tmp_path):
    with pytest.raises(ShoplearnError, match="cannot write"):
        checkpoint.save(trained(1), tmp_path / "no" / "such" / "dir.json")


def test_failed_save_keeps_the_old_file(good, monkeypatch):
    before = good.read_bytes()

    def boom(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpoint.os, "replace", boom)
    with pytest.raises(ShoplearnError):
        checkpoint.save(trained(10), good)
    assert good.read_bytes() == before
    assert list(good.parent.iterdir()) == [good]  # no temporary file left behind
