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

| Set | Tasks | Source |
|---|---|---|
| `core` | 300 | Dev split: 132 ask, 76 research, 53 investigate, 39 multi-turn |
| `core-test` | 200 | Test split, same mode mix as `core` |

| `core` level | Tasks | Definition |
|---|---|---|
| Easy | 156 | Teacher passes 3/4 or 4/4 runs; 4B passes 2/2 |
| Gap | 115 | Teacher passes 3/4 or 4/4 runs; 4B passes 0/2 or 1/2 |
| Ceiling | 29 | Teacher passes 0/4, 1/4 or 2/4 runs |

Levels were assigned when 83 tasks had only 2 teacher runs. After topping those up to 4, three tasks no longer match their definition (one easy at teacher 2/4, two ceiling at 3/4); they keep their original level.

## Baseline (`core`)

| Model | Runs per task | Pass | Easy | Gap | Ceiling |
|---|---|---|---|---|---|
| Teacher (27B INT4) | 4 | **0.913** | 0.994 | 0.954 | 0.319 |
| Student (4B base) | 2 | **0.655** | 1.000 | 0.278 | 0.293 |
| No-model control | 1 | 0.223 | 0.314 | 0.139 | 0.069 |

**Notes**
- Gap tasks are the distillation target: the teacher scores 0.95 and the 4B scores 0.28.
- Levels were assigned from these same runs, so the per-level scores are biased. Compare students on the 300-task total and on `core-test`.
- Teacher scores combine four runs with identical settings (one full dev run, two fill runs and one top-up).
