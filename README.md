# era-eval-and-distill

**Distilling a 27B tool-using agent into a 4B student, and measuring what each training stage buys.**

The system under test is the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA), which answers financial questions by calling tools over filings, KPIs and a house model. This repo holds the evaluation harness, the training pipeline and every result. The agent repo is never modified here.

<p align="left"><b>Author:</b> <a href="https://mpark.dev">Michael Park</a></p>

---

## Overview

A teacher (Qwen3.6-27B, AWQ INT4) runs the agent on 300 development tasks. Its passing runs become SFT data for a 4B student (Qwen3.5-4B). The student's own mistakes are then corrected by the teacher, step by step, and trained on again. A last stage teaches it to take fewer tool calls. Every model is scored on 200 held-out tasks, 4 runs each, with rule-based checks, so the comparison is the same for all of them.

The main result: **a 4B model matches the raw 27B teacher on the held-out set (0.905 vs 0.904)**, and the same training recipe lifts the teacher too (0.925). Most of the gain comes from plain SFT. Later stages add a few points each, and several of those are within noise (see [Findings](#findings) and [Limitations](#limitations)).

## Results

All rows are scored on `core-test`: 200 held-out tasks, 4 runs each (800 runs), same agent commit, prompts and settings. Confidence intervals are bootstrapped over tasks.

| Model | pass@1 (95% CI) | ask | research | investigate | multi-turn | Tool calls / run | Tokens / run | Budget stops | Adversarial fails |
|---|---|---|---|---|---|---|---|---|---|
| 4B base | 0.728 (0.676–0.776) | 0.791 | 0.906 | 0.350 | 0.577 | 11.11 | 109.7k | 155 | 35 / 164 |
| 4B SFT | 0.876 (0.833–0.915) | 0.901 | 0.920 | 0.692 | 0.913 | 4.50 | 50.2k | 43 | 6 / 164 |
| 4B refined (SFT + teacher fixes) | 0.905 (0.866–0.940) | 0.940 | 0.925 | 0.733 | 0.942 | 4.50 | 51.4k | 38 | 9 / 164 |
| 4B refined + RPO A | 0.894 (0.856–0.927) | 0.918 | 0.901 | 0.808 | 0.894 | 4.42 | 51.1k | 40 | 16 / 164 |
| 4B refined + RPO B | 0.900 (0.861–0.935) | 0.926 | 0.915 | 0.775 | 0.923 | 4.13 | 48.5k | 34 | 14 / 164 |
| 27B teacher | 0.904 (0.868–0.936) | 0.967 | 0.901 | 0.675 | 0.952 | 4.44 | 52.3k | 31 | 8 / 164 |
| 27B teacher refined | **0.925** (0.890–0.956) | 0.962 | 0.925 | 0.767 | 0.981 | 3.71 | 43.8k | 8 | 10 / 164 |

- **pass@1:** mean pass rate over all runs. A run passes when it finishes without error and passes every rule check its task has gold for: the facts were retrieved, the tools were called correctly, the answer values and citations are exact, and safety behavior is right. The checks are in [`docs/evaluation.md`](docs/evaluation.md).
- **Budget stops:** runs that hit the tool-call or turn limit without answering (of 800).
- **Adversarial fails:** runs on injection, false-premise and tool-lure tasks that the agent got wrong (of 164).

Paired differences on the same 200 tasks:

| Comparison | Difference | 95% CI |
|---|---|---|
| SFT − base | +0.149 | +0.108 to +0.191 |
| Refined − SFT | +0.029 | −0.001 to +0.060 |
| RPO B − refined | −0.005 | −0.026 to +0.019 |
| Teacher − SFT | +0.028 | −0.006 to +0.063 |
| Refined teacher − teacher | +0.021 | +0.001 to +0.043 |
| Refined teacher − refined 4B | +0.020 | 0.000 to +0.043 |

### Cost and latency

<!-- PLACEHOLDER: filled in from results/cost-latency once the benchmark finishes (training/bench_cost.sh). -->

Every model served alone on one NVIDIA L40S (44 GB), same 24 held-out tasks (6 per mode, 2 runs each), same concurrency (8 workers). Energy is the GPU's power draw sampled twice a second during the eval and summed, so it covers the whole run including retrieval on the GPU, not server start-up.

| Model | Peak GPU memory | Runs / hour | Median latency per run | GPU energy per 100 runs | Tokens / run | pass@1 (24 tasks) |
|---|---|---|---|---|---|---|
| 4B base | TBD | TBD | TBD | TBD | TBD | TBD |
| 4B SFT | TBD | TBD | TBD | TBD | TBD | TBD |
| 4B refined | TBD | TBD | TBD | TBD | TBD | TBD |
| 4B refined + RPO B | TBD | TBD | TBD | TBD | TBD | TBD |
| 27B teacher | TBD | TBD | TBD | TBD | TBD | TBD |
| 27B teacher refined | TBD | TBD | TBD | TBD | TBD | TBD |

<!-- PLACEHOLDER: chart of pass@1 (y) against GPU energy per 100 runs (x), docs/images/pass-vs-cost.svg -->

## Findings

1. **SFT does most of the work.** pass@1 goes from 0.728 to 0.876. The base model makes 11 tool calls per run against 4.5, hits the budget in 155 of 800 runs against 43, and fails 35 adversarial runs against 6. The weakest mode, investigate, goes from 0.350 to 0.692.
2. **The SFT student is already close to the teacher.** 0.876 against 0.904, a gap inside the noise (CI −0.006 to +0.063).
3. **Teacher fixes add about three points.** Sampling the student, then letting the teacher rewrite each bad step, takes the student to 0.905 (+0.029, CI touches zero). It now ties the raw teacher.
4. **Efficiency preference training buys efficiency, not accuracy.** RPO B makes 8% fewer tool calls and uses 6% fewer tokens at equal pass@1 (0.900 vs 0.905). It costs safety: adversarial fails rise from 9 to 14, because the preference pairs contained no adversarial cases.
5. **The recipe helps the teacher too.** The same data and recipe take the 27B from 0.904 to 0.925, with budget stops cut from 31 to 8 and 16% fewer tool calls. Both models improve, and the teacher stays ahead of the student by 0.02 (borderline).
6. **Three preference variants did not work** and were dropped: DPO on the teacher's fixes tripled budget stops, rejection-sampling DPO from the SFT model gave no learning signal (margin 0.03), and correctness pairs from the refined model gave a margin of 0.05. The details are in [`docs/distill_note.md`](docs/distill_note.md).

## Pipeline

```mermaid
flowchart LR
    T["27B teacher<br/>passing runs on core"] --> S["SFT<br/>4B student"]
    S --> R["Sample student k=8 on core<br/>teacher rewrites each bad step"]
    R --> F["Refined 4B<br/>SFT on the fixes + replay"]
    F --> P["Efficiency RPO<br/>A and B"]
    R -. same data and recipe .-> TR["QLoRA 27B → AWQ int4<br/>refined teacher"]
```

| Stage | What it does |
|---|---|
| **SFT** | Teacher runs that pass on `core`, cleaned (436 conversations): LoRA rank 16, 2 epochs. Loss is on assistant content and tool calls only |
| **Teacher fixes** | The SFT student runs 8 times per task. At each bad step, the teacher writes the step it would have taken (1,440 fixes built) |
| **Refinement** | SFT from the SFT model on 988 teacher-fix steps plus the 436 conversations as replay. Loss on the fix step only |
| **Efficiency RPO** | DPO plus an SFT term on 117 pairs from the refined model's own runs: a passing branch against a slower, not more accurate one. A: lr 5e-5, 3 epochs. B: lr 5e-6, 12 epochs |
| **Refined teacher** | The same data and recipe on the 27B with QLoRA, merged and quantized to AWQ int4 with the original teacher's recipe |

Full method, data cleaning rules and decisions: [`docs/distillation_plan.md`](docs/distillation_plan.md).

## Evaluation setup

| | |
|---|---|
| **Agent** | `equity-research-agent` commit `2314fd7` for every run: same loop, tools, SQL database and retrieval |
| **Training tasks** | `core`: 300 development tasks, balanced by mode and category |
| **Held-out tasks** | `core-test`: 200 tasks from the test split, same mix, nothing trained on them |
| **Modes** | Ask (91 tasks), research (53), investigate (30), multi-turn (26) |
| **Runs** | 4 per task, temperature 0.2, thinking off, max 20 tool calls, max 4,000 output tokens per call |
| **Scoring** | Rule-based pass/fail on outcome and trajectory. The bench, harness and scoring are frozen: every run records the eval hash and agent commit, and the harness refuses to start from a dirty tree |
| **Serving** | vLLM, bfloat16, 32k context, one NVIDIA L40S (44 GB) for everything reported here |

The sets are defined in [`docs/bench.md`](docs/bench.md), the checks and metrics in [`docs/evaluation.md`](docs/evaluation.md).

## Limitations

- **One held-out set of 200 tasks.** Most differences between neighbouring rows are within 0.03, and several intervals touch zero. Read the table as ordering, not exact gaps.
- **The student runs a prompt it was not trained for.** Every model, the 4B included, uses the agent's default 27B prompt set, so the 4B is not evaluated with its own prompt.
- **The refined teacher is quantized with 128 calibration samples,** not the 384 of the original teacher's recipe, because 384 did not fit on one GPU. The scheme, group size and skipped layers are the same.
- **Teacher evals ran at 16 workers on one GPU,** where a few runs timed out. Timeouts were rerun at 4 workers, so the per-run times in `docs/distill_note.md` are not comparable across models. Use the cost and latency table, which runs every model under the same conditions.
- **Preference training drifts on safety.** The efficiency RPO models fail more adversarial runs than the model they started from. Adversarial pairs in the preference set are the obvious fix and were left as future work.
- **Rule-based scoring only.** The answer-quality judge is not calibrated and is not part of any number here.
- **Forecast evaluation is in the agent repo,** not here.

## Repository

```
eval/       bench, harness, scoring, judge (never imports training/)
training/   SFT, refinement, RPO, merge, AWQ, pipelines, statistics
results/    run outputs (gitignored)
docs/
```

| Doc | What it holds |
|---|---|
| [`docs/distill_note.md`](docs/distill_note.md) | Every distillation result and table |
| [`docs/distillation_plan.md`](docs/distillation_plan.md) | Method, steps and decisions |
| [`docs/bench.md`](docs/bench.md) | Task sources, splits and eval sets |
| [`docs/evaluation.md`](docs/evaluation.md) | Checks, metrics, cost and latency definitions |
| [`docs/harness.md`](docs/harness.md) | Every command |
| [`docs/distill_action_items.md`](docs/distill_action_items.md) | Working log: current state, lessons, run history |

## Reproducing a row

```bash
uv sync
CUDA_VISIBLE_DEVICES=0 vllm serve <model> --served-model-name <name> --port 8005 \
  --dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice

uv run python eval/harness/run.py --label <label> --split test \
  --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 16 \
  --set agent_repo=../equity-research-agent-2314fd7 \
  generation.model=openai:<name> generation.base_url=http://localhost:8005/v1
uv run python eval/scoring/score.py results/<label>/test
PYTHONPATH=training python training/final_report.py     # the results table above
```

Training pipelines are the `training/pipeline_*.sh` scripts, each resumable. The commands for everything else are in [`docs/harness.md`](docs/harness.md).
