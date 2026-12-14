# era-eval-and-distill

**Distilling a 27B equity-research agent into a 4B student, and measuring what each training stage buys.**

<p align="left"><b>Author:</b> <a href="https://mpark.dev">Michael Park</a></p>

---

## Overview

The [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA) is an AI financial analyst. It researches eight US travel and mobility companies, answers questions with cited evidence from SEC filings and earnings releases, builds forecasts and scenarios from its own financial model, investigates multi-part questions, and holds multi-turn conversations. It reasons only with what was public as of a chosen date, and it declines questions it cannot ground. This repo is the evaluation and training side: the agent repo is never modified here.

A large model runs this agent well but is costly to serve. This project asks how much of that ability a small model can learn, and what each training stage contributes:

1. A **teacher** (Qwen3.6-27B) runs the agent on 300 training tasks. Its successful runs become training data for a **student** (Qwen3.5-4B).
2. The student's own mistakes are corrected by the teacher, step by step, and the student is trained on those corrections.
3. A last stage teaches the student to reach answers in fewer tool calls.
4. The same corrections are applied to the teacher, to see whether the recipe helps a large model too.

Every model is scored the same way on 200 tasks it never trained on.

The main result: **a 4B model matches the raw 27B teacher on those held-out tasks (0.905 vs 0.904)**, and the same recipe lifts the teacher as well (0.925). Most of the gain comes from plain supervised fine-tuning. Later stages add a few points each, and several of those are within noise (see [Findings](#findings) and [Limitations](#limitations)).

### The tasks

Tasks come from **ERA-Bench**, built for this agent. Each task is a question (or a short conversation) read as of a specific date, with a gold answer taken from source data (SEC XBRL filings, earnings-release KPIs, the agent's financial model), never from the agent's own output. Tasks are imported from the agent's gold sets, generated from templates over that data, or drafted by hand. Every task has one of four modes:

| Mode | What the agent must do | Example |
|---|---|---|
| **Ask** | Answer a factual question with every number cited, or decline | *Did Instacart's Q1 2026 adjusted EBITDA land above, within or below its guidance?* |
| **Research** | Report what the house model says: forecasts, scenarios, valuation, variance | *If Airbnb's take rate falls 50 bps, what happens to 2027E adjusted EBITDA?* |
| **Investigate** | Plan and run several sub-questions, then explain why | *What was TripAdvisor's adjusted EBITDA margin in Q2 2026, and is our 2027E higher or lower?* |
| **Multi-turn** | Hold a conversation: resolve references, switch modes, avoid drifting | *"What's our 2027 EBITDA estimate for Lyft?"* then *"What if take rate is 50 bps lower?"* |

Some tasks are **adversarial** on purpose: a prompt injection planted in a document, a question with a false premise, a forecast requested in a mode that cannot give one. Scoring is rule-based: numbers, citations, tool use and refusals are checked by code, with no model judging.

The benchmark has a development split and a test split. Training uses only the development split:

| Set | Tasks | Used for |
|---|---|---|
| `core` | 300 | Everything the models learn from. Picked from the development split, balanced by mode and category |
| `core-test` | 200 | **Held out.** Picked from the test split with the same mix, never trained on, used for every number in the results below |

### Terms

| Term | Meaning |
|---|---|
| **Teacher / student** | The large model whose behavior is copied (27B) and the small model being trained (4B) |
| **Run, k** | One attempt at one task. Each task is run k times (k = 4 for results), because the agent is not deterministic |
| **pass@1** | The average pass rate over runs. A run passes when it finishes without error and passes every rule check its task has gold for: facts retrieved, tools used correctly, answer values and citations exact, safety behavior right |
| **95% CI** | A 95% confidence interval, bootstrapped over tasks. If two models' intervals overlap heavily, the gap may be noise |
| **SFT** | Supervised fine-tuning: training the student to reproduce the teacher's successful runs |
| **Teacher fixes** | Run the student, find a step where it went wrong, and have the teacher write the step it would have taken. Training on these is the "refined" stage |
| **DPO / RPO** | Preference training. DPO teaches a model to prefer a chosen step over a rejected one. **RPO** adds an SFT term so the model does not drift away from what it already does well |
| **LoRA / QLoRA** | Training a small set of added weights instead of the whole model. QLoRA does it on a 4-bit copy of the base model, which is what lets the 27B be trained on one GPU |
| **AWQ INT4** | A way to compress a model to 4-bit weights so it fits and runs fast on one GPU. The teacher is served this way |
| **Budget stop** | A run that hit the tool-call or turn limit without producing an answer |
| **Adversarial fails** | Runs on the adversarial tasks (above) that the agent got wrong, out of 164 such runs |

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

Cost depends on the hardware, so the table separates what travels from what does not.

- **Portable:** parameters, weight memory, tool calls and tokens per run (from the 800 runs above), and an **estimated compute** per run of 2 × parameters × tokens. This is a rough proxy: it ignores that decoding is limited by memory bandwidth and that retrieval has fixed costs, so it overstates the 4B's advantage.
- **Measured on one NVIDIA L40S (44 GB):** runs per hour and median latency, with each model served alone on the same 24 held-out tasks (6 per mode, 2 runs each) at 8 workers. Read these as ratios between models, not as absolute numbers.

| Model | Parameters | Weights in GPU memory | Tool calls / run | Tokens / run | Estimated compute / run | Runs / hour (L40S) | Median latency (L40S) |
|---|---|---|---|---|---|---|---|
| 4B base | 4B | 8.0 GB | 11.11 | 109.7k | 0.88 PFLOP | 209 | 95 s |
| 4B SFT | 4B | 8.0 GB | 4.50 | 50.2k | 0.40 PFLOP | 356 | 69 s |
| 4B refined | 4B | 8.0 GB | 4.50 | 51.4k | 0.41 PFLOP | 425 | 54 s |
| 4B refined + RPO B | 4B | 8.0 GB | 4.13 | 48.5k | 0.39 PFLOP | 398 | 57 s |
| 27B teacher | 27B | 18.0 GB | 4.44 | 52.3k | 2.83 PFLOP | 95 | 196 s |
| 27B teacher refined | 27B | 18.0 GB | 3.71 | 43.8k | 2.36 PFLOP | 105 | 212 s |

<p align="center"><img src="docs/images/pass-vs-compute.svg" alt="pass@1 on core-test against estimated compute per run: the 4B student improves from base to SFT to refined at falling compute, while the 27B teacher and refined teacher sit at about six times the compute" width="720"></p>

- **The refined 4B does the same work as the refined teacher with about a sixth of the estimated compute.** Measured on the L40S, it runs 4× as many runs per hour (425 against 105) at about a quarter of the latency (54 s against 212 s), and its weights are 2.25× smaller (8.0 against 18.0 GB).
- **SFT more than halves the base model's cost.** The base 4B makes 11 tool calls per run, against 4.5 after SFT, and uses 110k tokens per run, against 50k.
- **RPO B shows no measurable throughput gain** (398 runs per hour against 425 for the refined 4B), even though it makes 8% fewer tool calls on the 800-run eval. With 48 runs per model in the speed benchmark, differences of this size are noise.
- **The refined teacher uses 16% fewer tokens than the teacher** (43.8k against 52.3k), but the speed benchmark cannot separate the two at 48 runs each.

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
- **Teacher evals ran at 16 workers on one GPU,** where a few runs timed out. Timeouts were rerun at 4 workers, so the per-run times in `docs/distill_note.md` are not comparable across models. Use the cost and latency table, where every model ran alone on the GPU under the same conditions.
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
