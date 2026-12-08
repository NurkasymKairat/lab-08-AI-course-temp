"""The program as the marker runs it: ``python -m shoplearn`` in a subprocess."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lab08_core as core
from conftest import reference_q
from shoplearn import GAMMA
from shoplearn.learners import bellman_backup

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def ok(*args):
    proc = run(*args)
    assert proc.returncode == 0, proc.stderr
    return proc


def evaluate(path):
    return json.loads(ok("evaluate", path).stdout)


def assert_clean_failure(proc, *fragments, out=None):
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr and "Traceback" not in proc.stdout
    assert 0 < len(proc.stderr.strip().splitlines()) <= 5, proc.stderr
    for fragment in fragments:
        assert fragment in proc.stderr, proc.stderr
    if out is not None:
        assert not Path(out).exists(), "--out must not be written on failure"


# --- train / resume / evaluate ----------------------------------------------------------------


def test_split_training_gives_the_same_hash_as_one_session(tmp_path):
    whole, split = tmp_path / "whole.json", tmp_path / "split.json"
    ok("train", "--fee", 200, "--days", 700, "--seed", 4, "--out", whole)
    ok("train", "--fee", 200, "--days", 150, "--seed", 4, "--out", split)
    ok("train", "--fee", 200, "--days", 50, "--seed", 4, "--resume", split, "--out", split)
    ok("train", "--fee", 200, "--days", 500, "--seed", 4, "--resume", split, "--out", split)
    a, b = evaluate(whole), evaluate(split)
    assert a == b
    assert a["days_trained"] == 700


def test_evaluate_reports_the_contract_keys(tmp_path):
    path = tmp_path / "run.json"
    ok("train", "--fee", 200, "--days", 3000, "--seed", 0, "--out", path)
    report = evaluate(path)
    params = core.ShopParams(order_fixed_cost=200)
    q = reference_q(200, 0, 3000)
    policy = core.greedy_policy(q, core.legal_mask(params))
    assert report["days_trained"] == 3000 and report["fee"] == 200 and report["seed"] == 0
    assert report["score"] == core.score_policy(params, policy, GAMMA)
    assert report["optimum"] == core.run_value_iteration(params, GAMMA, bellman_backup).score
    assert report["regret"] == report["optimum"] - report["score"]
    assert report["policy"] == policy.probs.argmax(axis=1).tolist()
    assert len(report["policy"]) == 11
    expected = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert report["q_sha256"] == expected


def test_same_command_same_table(tmp_path):
    for name in ("x.json", "y.json"):
        ok("train", "--fee", 50, "--days", 400, "--seed", 9, "--epsilon", 0.3,
           "--out", tmp_path / name)
    assert evaluate(tmp_path / "x.json") == evaluate(tmp_path / "y.json")


def test_known_hash_guards_against_silent_changes(tmp_path):
    """Pinned once from this program; any change to the learner or the resume path shows here."""
    path = tmp_path / "run.json"
    ok("train", "--fee", 200, "--days", 3000, "--seed", 0, "--out", path)
    assert evaluate(path)["q_sha256"] == (
        "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180")


def test_resume_accepts_matching_optional_settings(tmp_path):
    path = tmp_path / "run.json"
    ok("train", "--fee", 0, "--days", 10, "--seed", 1, "--half-life", "inf", "--alpha", 0.7,
       "--out", path)
    ok("train", "--fee", 0, "--days", 10, "--seed", 1, "--half-life", "inf", "--resume", path,
       "--out", path)
    report = evaluate(path)
    assert report["half_life"] == "inf" and report["alpha"] == 0.7
    assert report["days_trained"] == 20


# --- compare ----------------------------------------------------------------------------------


def test_compare_prints_one_object_with_three_routes():
    proc = ok("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    report = json.loads(proc.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    assert [r["route"] for r in report["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()
    assert ok("compare", "--fee", 200, "--days", 300, "--n-seeds", 2).stdout == proc.stdout


# --- failures ---------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [
    ["--fee", "-1"], ["--fee", "1.5"], ["--fee", "abc"], ["--days", "0"], ["--seed", "-3"],
    ["--alpha", "0"], ["--alpha", "1.2"], ["--alpha", "nan"], ["--half-life", "0"],
    ["--half-life", "-5"], ["--half-life", "nan"], ["--epsilon", "-0.1"], ["--epsilon", "1.01"],
])
def test_out_of_range_argument(tmp_path, bad):
    args = {"--fee": "200", "--days": "10", "--seed": "0"}
    out = tmp_path / "out.json"
    flat = [x for k, v in args.items() if k != bad[0] for x in (k, v)]
    assert_clean_failure(run("train", *flat, *bad, "--out", out), bad[0], out=out)


@pytest.mark.parametrize("missing", ["--fee", "--days", "--seed", "--out"])
def test_missing_argument(tmp_path, missing):
    args = {"--fee": "200", "--days": "10", "--seed": "0", "--out": str(tmp_path / "o.json")}
    flat = [x for k, v in args.items() if k != missing for x in (k, v)]
    assert_clean_failure(run("train", *flat), missing, out=tmp_path / "o.json")


def test_compare_needs_two_seeds():
    assert_clean_failure(run("compare", "--fee", 0, "--days", 10, "--n-seeds", 1), "--n-seeds")


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "saved.json"
    ok("train", "--fee", 200, "--days", 120, "--seed", 2, "--epsilon", 0.1, "--out", path)
    return path


@pytest.mark.parametrize("change,name", [
    (["--fee", "100", "--seed", "2"], "--fee"),
    (["--fee", "200", "--seed", "3"], "--seed"),
    (["--fee", "200", "--seed", "2", "--epsilon", "0.2"], "--epsilon"),
    (["--fee", "200", "--seed", "2", "--alpha", "0.4"], "--alpha"),
    (["--fee", "200", "--seed", "2", "--half-life", "inf"], "--half-life"),
])
def test_resume_mismatch(tmp_path, saved, change, name):
    out = tmp_path / "out.json"
    proc = run("train", *change, "--days", 5, "--resume", saved, "--out", out)
    assert_clean_failure(proc, "do not match", name, out=out)


def test_resume_mismatch_leaves_the_checkpoint_untouched(saved):
    before = saved.read_bytes()
    proc = run("train", "--fee", 1, "--seed", 2, "--days", 5, "--resume", saved, "--out", saved)
    assert_clean_failure(proc, "do not match")
    assert saved.read_bytes() == before


@pytest.mark.parametrize("damage", ["missing", "truncated", "empty", "garbage", "version"])
def test_damaged_checkpoint(tmp_path, saved, damage):
    if damage == "missing":
        saved.unlink()
    elif damage == "truncated":
        saved.write_bytes(saved.read_bytes()[:-40])
    elif damage == "empty":
        saved.write_bytes(b"")
    elif damage == "garbage":
        saved.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(100))
    else:
        doc = json.loads(saved.read_text())
        doc["version"] = 99
        saved.write_text(json.dumps(doc))
    out = tmp_path / "out.json"
    assert_clean_failure(run("evaluate", saved), str(saved.name))
    assert_clean_failure(run("train", "--fee", 200, "--seed", 2, "--days", 5,
                             "--resume", saved, "--out", out), out=out)


def test_unwritable_out(tmp_path):
    out = tmp_path / "no" / "dir" / "x.json"
    assert_clean_failure(run("train", "--fee", 0, "--days", 1, "--seed", 0, "--out", out),
                         "cannot write", out=out)
