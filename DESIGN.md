# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Table Q (11 × 11) | Saved, legal entries as JSON floats, illegal ones as `null` | It is what was learned. `json` writes floats with `repr`, which reads back to the same double, so resuming is bit-exact. `null` keeps the file strict JSON; the legality mask turns it back into `-inf`. |
| Visit count of every (state, action) pair | Saved | Sets the step size `alpha / (1 + n / half_life)` of the next update; without it the step sizes would restart at `alpha`. |
| Shop state: stock, day of the 100-day episode, demand generator state | Saved (`InventoryEnv.get_state()`) | The next day's demand comes from the generator, and the episode cut (reset after day 100) depends on the day counter. |
| Agent's exploration generator state | Saved (`bit_generator.state`) | Epsilon-greedy draws from it; re-seeding would repeat old exploration draws. |
| Settings: fee, seed, alpha, half-life, epsilon | Saved | Needed to continue and to refuse a resume with different settings. |
| Days trained in total | Saved | Reported by `evaluate`; also cross-checked against the visit counts and the episode day when loading. |
| Current state `s` of the loop | Recomputed: it is the shop's stock | In `run_q_learning` the loop variable is always the environment's stock, so storing it twice would only add a way to disagree. |
| Legality mask, `ShopParams` | Recomputed from the fee | Pure functions of the fee. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | Cheap (about 0.1 s for the whole `evaluate` command) and derived from Q and the fee, so storing them could only make them stale. |
| Format version and SHA-256 of the payload | Saved | To refuse files from another version and files that are truncated or edited but still parse. |

**Why not save only fee, seed and days and replay?** Replaying is correct (the program is
deterministic) but it is not remembering: the cost grows with everything trained so far. On my machine
training 200 000 days took 3.8 s, while resuming that checkpoint for one more day took 0.12 s in total
and the file is 4 071 bytes whatever the number of days. Replay also breaks silently as soon as anything
the replay depends on changes between sessions: a different numpy version whose generator stream or
`choice` differs, an edited learner function, a fix in the loop. Then the "resumed" table is not the
one that was trained and nothing reports it. A saved state is the learned table itself; the code
only has to continue it.

## 2. Tools and storage

- **Checkpoint format: JSON** (one file, format version + SHA-256 + payload). Alternative: NumPy
  `.npz` (or pickle). JSON is readable in an editor, holds the generator states (Python dicts with
  128-bit integers) without conversion, and its float round trip is exact. `.npz` would need a
  second place for the generator states, and pickle executes code on load, which is wrong for a file
  someone may hand you. Writing is atomic (temporary file, `fsync`, `os.replace`), so a crash during a
  save leaves the previous checkpoint intact.
- **Command line library: `argparse`** (standard library). Alternative: Click or Typer. argparse already
  gives sub-commands, required options, per-argument type checks with a usage line and exit code 2,
  and adds no dependency to pin.
- **Test tool: pytest.** Alternative: `unittest`. Parametrised tests cover the many bad-argument and
  split-point cases in a few lines, `tmp_path` gives every test its own directory, and `monkeypatch`
  lets a test count `InventoryEnv.step` calls to prove that resuming does not replay.
- **Dependency pinning: `requirements.txt`** with exact `==` versions (numpy 2.5.5, pytest 9.2.0) for a
  fresh `venv` on Python 3.12. Alternative: uv with `uv.lock`. Two dependencies need no resolver; pip
  and venv come with Python, so a grader needs nothing extra. `pyproject.toml` only holds the
  project metadata and the pytest configuration.
- **CI: GitHub Actions**, `.github/workflows/tests.yml`, on every push and pull request. Alternative:
  GitLab CI, which would mean moving the repository. It runs the tests and the README commands on
  Ubuntu and on macOS (the reference solution ran on Apple silicon), both on Python 3.12.

## 3. Failure behaviour

All of these print one line on standard error, exit non-zero, show no traceback and do not write `--out`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing, or a directory | exit 1, "does not exist" / "is a directory" | `test_checkpoint.py::test_missing_file`, `test_directory_instead_of_file`; `test_cli.py::test_damaged_checkpoint[missing]` |
| Checkpoint truncated, empty or binary | exit 1, "is damaged (not valid JSON …)" | `test_checkpoint.py::test_truncated_file`, `test_binary_garbage`; `test_cli.py::test_damaged_checkpoint` |
| Valid JSON but not a checkpoint | exit 1, "is not a shoplearn checkpoint" | `test_checkpoint.py::test_other_json_file` |
| Other format version | exit 1, "has format version 2; this program reads version 1" | `test_checkpoint.py::test_unknown_format_version`; `test_cli.py::test_damaged_checkpoint[version]` |
| Edited contents | exit 1, "checksum does not match" | `test_checkpoint.py::test_edited_value_fails_the_checksum` |
| Edited with a recomputed checksum but inconsistent (e.g. days ≠ sum of visits) | exit 1, "is damaged (…)" | `test_checkpoint.py::test_consistent_but_impossible_payload_is_refused` |
| Missing argument / out of range / not a number / `nan` | exit 2, argparse usage line naming the argument | `test_cli.py::test_missing_argument`, `test_out_of_range_argument`, `test_compare_needs_two_seeds` |
| Resume with a different fee, seed, alpha, half-life or epsilon | exit 1, "resume settings do not match …: --fee 100 but the checkpoint has 200" | `test_cli.py::test_resume_mismatch`, `test_resume_mismatch_leaves_the_checkpoint_untouched` |
| `--out` cannot be written (missing directory, disk full) | exit 1, "cannot write checkpoint"; the old file is kept, no temporary file left | `test_checkpoint.py::test_save_into_missing_directory_fails_cleanly`, `test_failed_save_keeps_the_old_file`; `test_cli.py::test_unwritable_out` |
| Unexpected exception | exit 1, "internal error: …" (traceback only with `SHOPLEARN_DEBUG=1`) | not tested (no known way to trigger it) |

**Not handled: two sessions writing the same checkpoint at once.** Each save is atomic, but if two
`train --resume run.json --out run.json` processes start from the same file, the one that finishes last
wins and the other's days are lost without a message. Handling it would take a lock file taken before
loading and held until the save (e.g. `fcntl.flock`, with a different mechanism on Windows), or a
generation counter in the checkpoint that the save checks has not changed since the load.

## 4. AI-use declaration

I used **Claude (Anthropic, Claude Opus 5.5, in the claude.ai app)** as a coding assistant during this lab. I used it to help implement parts of the project based on the assignment README and `lab08_core.py`. The template files `lab08_core.py` and `.gitignore` were provided by the instructor.

I worked on the project structure, reviewed the generated code, and checked how the different components fit together. I also worked with the Git history, replayed the commits onto my repository created from the template, and pushed the final version.

The three learner functions were originally developed with Claude for my Lab 07. I reused them in this lab and checked that the results were consistent with my previous work. With these functions, `compare --fee 200 --n-seeds 10` gives a Q-learning regret of 46.2 tenge at 30,000 days and 86.2 at 100,000 days, matching both Lab 07 and the instructor's reference.

My main work was testing and verifying the project. I ran the full test suite (81 tests passed) and executed the README commands on my own Mac using Python 3.12. I compared the training results with the Linux output and confirmed that the `q_sha256` values matched. I also updated the README example output and the timings in §1 based on my own runs.

Finally, I reviewed the checkpoint implementation and worked to understand how it restores the training state and makes a resumed run produce the same result as a single uninterrupted run. This helped me understand the implementation and verify that the project behaved as expected.
