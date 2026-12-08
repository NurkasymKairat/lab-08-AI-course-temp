# shoplearn — a Q-learning shop manager that remembers

Lab 08, Reinforcement Learning, Narxoz University · Nurkassym Kairat

The Lab 07 learner (tabular Q-learning for a one-product shop) as a command-line program. It trains,
writes a checkpoint, and continues from that checkpoint in a later session **exactly** where it stopped:
training 1000 days and then 2000 more gives the same table, bit for bit, as training 3000 days at once,
and the resumed session plays only the 2000 new days.

## Quick start (from a fresh clone)

Needs **Python 3.12** and git.

```bash
git clone https://github.com/NurkasymKairat/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # numpy and pytest, exact versions

python -m pytest                     # the test suite (about 10 s)

python -m shoplearn train --fee 200 --days 1000 --seed 0 --out run.ckpt.json
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume run.ckpt.json --out run.ckpt.json
python -m shoplearn evaluate run.ckpt.json
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Run every command from the repository root. `evaluate` on the checkpoint above prints (one line,
shortened here):

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "score": 5432.083278649932,
 "optimum": 6065.478214693591, "regret": 633.3949360436591,
 "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "policy_rule": "irregular",
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180", ...}
```

Training the same 3000 days in one session gives the same `q_sha256`.

## Commands

### `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`), tenge | integer ≥ 0 | required |
| `--days` | days to train **in this run** | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write (may equal `--resume`) | path | required |
| `--resume` | checkpoint to continue from | path | — |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, or `inf` | 50 |
| `--epsilon` | exploration probability | [0, 1] | 0.2 |

Without `--resume` the table is the one `lab08_core.run_q_learning` builds for the same settings. With
`--resume`, `--fee` and `--seed` must match the file; `--alpha`, `--half-life`, `--epsilon` may be left
out (the saved values apply) and must match if given. The discount factor is γ = 0.95 throughout.

### `evaluate FILE`

Prints one JSON object: `days_trained`, `fee`, `seed`, `score` (exact discounted value of the greedy
policy from the starting stock), `optimum` (value iteration with `bellman_backup`), `regret`,
`policy` (order for stock 0…10), `q_sha256`, plus `policy_rule`, `alpha`, `half_life`, `epsilon`, `gamma`.

### `compare --fee F --days N --n-seeds K`

Runs `compare_strategies` (order-up-to sweep, value iteration, Q-learning with N days) on seeds
0…K−1, K ≥ 2, and prints one JSON object with `fee`, `days`, `n_seeds`, `optimum` and one entry per route
in `routes` (all fields of `Comparison.rows()` except the wall-clock seconds, so the output is
reproducible).

### Errors

A missing, truncated, edited or foreign checkpoint, an argument out of range, or a `--resume` whose
settings differ from the file: the program prints one line on standard error and exits non-zero
(1 for file and settings problems, 2 for argument problems). It does not write `--out`, and an existing
checkpoint is replaced only by a complete new one. `SHOPLEARN_DEBUG=1` shows tracebacks of unexpected
errors.

## Layout

```
lab08_core.py           the supplied shop and harness (unchanged)
shoplearn/
  learners.py           bellman_backup, epsilon_greedy, q_update (from Lab 07)
  trainer.py            run_q_learning split into set-up and train(n days)
  checkpoint.py         JSON checkpoint: save (atomic), load (validated)
  cli.py                argument parsing, the three commands, error reporting
  __main__.py           python -m shoplearn
tests/                  pytest suite (learners, trainer, checkpoint, command line)
.github/workflows/      CI: pytest on every push, Ubuntu and macOS
DESIGN.md               what is saved and why, tool choices, failure behaviour
```

## Development

Work happens on short branches merged into `main`; CI runs on every push. Checkpoints (`*.ckpt.json`)
are ignored by git.
