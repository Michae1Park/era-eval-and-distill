# Distillation lab notes

A running log of distillation experiments, results and insights. The newest entry goes at the bottom of the log. Update the summary tables as results come in.

## Setup

| | |
|---|---|
| **Teacher** | 27B int4 (config `8dd7828e`) |
| **Student** | 4B base (config `9d21ba39`) |
| **Agent** | `era` @ `2314fd7` |
| **Bench** | 1.1.0 (`16a69bd8ac32e822`) |
| **Eval set** | `core`: 300 dev tasks ([`core.tsv`](../eval/bench/testcases/tasks/core.tsv), [`coreset.py`](../eval/bench/src/coreset.py)) |
| **Held-out set** | `core-test`: 200 test tasks, same mode mix as `core` |
| **Scoring** | Rule-scored pass; tasks with `pass: null` are excluded |

**`core` composition**

| Level | Tasks | Definition |
|---|---|---|
| `easy` | 156 | Teacher and 4B both pass |
| `gap` | 115 | Teacher pass rate ≥ 0.75, 4B fails a sample |
| `ceiling` | 29 | Teacher pass rate < 0.75 |

| Mode | `ask` | `research` | `investigate` | `multi_turn` |
|---|---|---|---|---|
| Tasks | 132 | 76 | 53 | 39 |

## Scoreboard (`core`)

| Model | Samples/task | Pass | `easy` | `gap` | `ceiling` | Entry |
|---|---|---|---|---|---|---|
| Teacher 27B int4 | 4 | **0.913** | 0.994 | 0.954 | 0.319 | [E1](#e1--2026-12-09--baseline-on-core) |
| 4B base | 2 | **0.655** | 1.000 | 0.278 | 0.293 | [E1](#e1--2026-12-09--baseline-on-core) |
| No-model control | 1 | 0.223 | 0.314 | 0.139 | 0.069 | [E1](#e1--2026-12-09--baseline-on-core) |

## Log

### E1 · 2026-12-09 · Baseline on `core`

**Goal:** Measure the teacher, the 4B student and the no-model floor on `core` before any training.

**Runs**

| Model | Runs (`results/…`) | Samples |
|---|---|---|
| Teacher | `full-dev-teacher-2314fd7` (216 tasks), `dev-teacher-fill-2314fd7`, `dev-teacher-fill2-2314fd7`, `core-teacher-topup-2314fd7` | 1200 (4 per task) |
| 4B base | `dev-4b-base-2314fd7` | 600 (2 per task) |
| Control | `full-dev-control-2314fd7` | 300 (1 per task) |

**Results:** see the scoreboard. Teacher 0.913 vs. 4B 0.655: a 26-point gap, and the control floor is 0.223.

**Insights**
- **The headroom is in `gap` tasks.** On those, the teacher scores 0.954 and the 4B scores 0.278. This is the main distillation target.
- **`ceiling` tasks are hard for both models** (0.32 / 0.29). Teacher rollouts there will be sparse and noisy, so expect little from them.
- **The level split is biased.** Levels were assigned from these same runs, so the 4B's 1.000 on `easy` and its low `gap` score are partly selection effects. Compare trained students on the 300-task total and on `core-test`, not on the per-level scores.
- **The teacher numbers are stitched from four runs.** They all share one config hash, so they are comparable. The 83 filled tasks were topped up to 4 samples each.
- **Ignore the older runs.** `baseline-27b` (agent `894ed42`, bench 0.3.0) and `ab4b-pp1` (`894ed42`) come from older code and should not be used as baselines.

**Next:** Teacher rollouts on `core` (n=2, call log on) to build the SFT set. Check first whether the existing teacher runs logged calls that can be reused.
