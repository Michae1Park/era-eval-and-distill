# Distillation notes

## Setup

| | |
|---|---|
| **Teacher** | 27B int4 (config `8dd7828e`) |
| **Student** | 4B base (config `9d21ba39`) |
| **Agent / bench** | `era` @ `2314fd7` / 1.1.0 |
| **Eval set** | `core`: 300 dev tasks ([`core.tsv`](../eval/bench/testcases/tasks/core.tsv)); `core-test`: 200 test tasks |
| **Scoring** | Rule-scored pass; `pass: null` excluded |

| Level | Tasks | Definition |
|---|---|---|
| `easy` | 156 | Teacher and 4B both pass |
| `gap` | 115 | Teacher ≥ 0.75, 4B fails a sample |
| `ceiling` | 29 | Teacher < 0.75 |

## Baseline (`core`)

| Model | Samples/task | Pass | `easy` | `gap` | `ceiling` |
|---|---|---|---|---|---|
| Teacher 27B int4 | 4 | **0.913** | 0.994 | 0.954 | 0.319 |
| 4B base | 2 | **0.655** | 1.000 | 0.278 | 0.293 |
| No-model control | 1 | 0.223 | 0.314 | 0.139 | 0.069 |

| Model | Runs (`results/…`) |
|---|---|
| Teacher | `full-dev-teacher-2314fd7`, `dev-teacher-fill-2314fd7`, `dev-teacher-fill2-2314fd7`, `core-teacher-topup-2314fd7` |
| 4B base | `dev-4b-base-2314fd7` |
| Control | `full-dev-control-2314fd7` |

**Notes**
- `gap` is the distillation target (0.95 teacher vs. 0.28 4B).
- Levels were assigned from these same runs, so per-level scores are biased. Compare students on the 300-task total and on `core-test`.
- Teacher scores combine four runs that share one config.
