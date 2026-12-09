# Distillation notes

## Setup

**Models** (served with vLLM, bfloat16, 32k context, prefix caching off)

| Role | Model | Hardware |
|---|---|---|
| Teacher | Qwen3.6-27B, AWQ INT4 quantization (`cyankiwi/Qwen3.6-27B-AWQ-INT4`) | 2 GPUs, tensor parallel |
| Student | Qwen3.5-4B base (`Qwen/Qwen3.5-4B`) | 1 GPU |

**Generation and agent settings** (same for both models)

| Setting | Value |
|---|---|
| Thinking | Off |
| Temperature | 0.2 |
| Max output tokens per call | 4,000 |
| Max tool calls / turns | 20 / 20 |
| Max context | 20,000 tokens |
| Tool result cap | 16,000 characters |
| Timeout per task | Ask 15 min, research 20 min, multi-turn 30 min, investigate 45 min |
| Scoring | Rule-based pass/fail; tasks that can't be rule-scored are excluded |

**Eval sets**

| Mode | `core` | `core-test` |
|---|---|---|
| Ask | 132 | 91 |
| Research | 77 | 53 |
| Investigate | 53 | 30 |
| Multi-turn | 38 | 26 |
| **Total** | **300** | **200** |

`core-test` is held out and copies `core`'s mix of mode and category (30 combinations). It has no runs yet, so it has no levels.

| `core` level | Tasks | Definition |
|---|---|---|
| Easy | 156 | The teacher passes at least 3 of 4 runs, and the 4B passes both of its 2 runs. |
| Gap | 116 | The teacher passes at least 3 of 4 runs, but the 4B fails at least 1 of its 2 runs. |
| Ceiling | 28 | The teacher passes at most 2 of 4 runs, whatever the 4B does. |

## Baseline (`core`)

| Model | Runs per task | Pass | Easy | Gap | Ceiling |
|---|---|---|---|---|---|
| Teacher (27B INT4) | 4 | **0.914** | 0.997 | 0.953 | 0.295 |
| Student (4B base) | 2 | **0.655** | 1.000 | 0.276 | 0.304 |
| No-model control | 1 | 0.223 | 0.308 | 0.138 | 0.107 |

**Notes**
- Gap tasks are the distillation target: the teacher scores 0.95 and the 4B scores 0.28.
- Levels were assigned from these same runs, so the per-level scores are biased. Compare students on the 300-task total and on `core-test`.
- The teacher's 4 runs per task were collected over four eval jobs with identical settings.

## Data Analysis & Cleanup (`core`)