# era-eval-and-distill

**Distilling a 27B equity-research agent into a 4B student, and measuring what each training stage buys.**

<p align="left"><b>Author:</b> <a href="https://mpark.dev">Michael Park</a></p>

[Results](#results) · [Setup and method](#setup-and-method) · [Questions a skeptical reader might ask](#questions-a-skeptical-reader-might-ask) · [Findings](#findings) · [Limitations](#limitations)

---

## Overview

The [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA) is an AI financial analyst. It researches eight US travel and mobility companies, answers questions with cited evidence from SEC filings and earnings releases, builds forecasts and scenarios from its own financial model, investigates multi-part questions, and holds multi-turn conversations. It reasons only with what was public as of a chosen date, and it declines questions it cannot ground.

A large model runs this agent well but is costly to serve. This repo is the evaluation and training side of one question: **how much of that ability can a small model learn, and what does each training stage contribute?** The agent repo is never modified here.

1. A **teacher** (Qwen3.6-27B) runs the agent on 300 training tasks. Its successful runs become training data for a **student** (Qwen3.5-4B).
2. The student's own mistakes are corrected by the teacher, step by step, and the student is trained on those corrections.
3. A last stage teaches the student to reach answers in fewer tool calls.
4. The same corrections are applied to the teacher, to see whether the recipe helps a large model too.

**Main result:** a 4B student matches the raw 27B teacher on 200 held-out tasks (0.905 vs 0.904) while serving about 4.5× as many runs per hour at about a seventh of the estimated compute per run. The same recipe lifts the teacher to 0.925.

## Results

All quality numbers are scored on **`core-test`**: 200 held-out tasks from ERA-Bench, a benchmark of financial-analyst questions built for this agent. No model was trained on them, each model ran every task 4 times (800 runs), and scoring is rule-based. **Refined** means SFT plus teacher corrections. Unfamiliar terms are in the [glossary](#glossary).

### Quality

| Metric | 4B base | 4B SFT | 4B refined | + RPO A | + RPO B | 27B teacher | 27B refined teacher |
|---|---|---|---|---|---|---|---|
| pass@1 | 0.728 | 0.876 | 0.905 | 0.894 | 0.900 | 0.904 | **0.925** |
| ↳ 95% CI | *0.676–0.776* | *0.833–0.915* | *0.866–0.940* | *0.856–0.927* | *0.861–0.935* | *0.868–0.936* | *0.890–0.956* |
| pass^4 (all 4 runs pass) | 0.575 | 0.815 | 0.865 | 0.805 | 0.850 | 0.825 | 0.905 |
| ↳ 95% CI  | *0.505–0.640* | *0.760–0.865* | *0.815–0.910* | *0.750–0.860* | *0.800–0.895* | *0.770–0.875* | *0.865–0.945* |
| pass@4 (any of 4 runs passes) | 0.870 | 0.925 | 0.940 | 0.945 | 0.945 | 0.945 | 0.945 |
| Ask | 0.791 | 0.901 | 0.940 | 0.918 | 0.926 | 0.967 | 0.962 |
| Research | 0.906 | 0.920 | 0.925 | 0.901 | 0.915 | 0.901 | 0.925 |
| Investigate | 0.350 | 0.692 | 0.733 | 0.808 | 0.775 | 0.675 | 0.767 |
| Multi-turn | 0.577 | 0.913 | 0.942 | 0.894 | 0.923 | 0.952 | 0.981 |
| Tool calls / run | 11.11 | 4.50 | 4.50 | 4.42 | 4.13 | 4.44 | 3.71 |
| Tokens / run | 109.7k | 50.2k | 51.4k | 51.1k | 48.5k | 52.3k | 43.8k |
| Budget stops (of 800) | 155 | 43 | 38 | 40 | 34 | 31 | 8 |
| Adversarial fails (of 164) | 35 | 6 | 9 | 16 | 14 | 8 | 10 |

- **pass@1** is the mean pass rate over runs. A run passes when it finishes without error and passes every rule check its task has gold for: facts retrieved, tools used correctly, answer values and citations exact, safety behavior right. The checks are in [`docs/evaluation.md`](docs/evaluation.md).
- **pass^4** is the share of tasks where all 4 runs pass. It measures consistency, which matters for an agent because a user gets one run.
- **pass@4** is the share of tasks where at least one run passes. It is a capability ceiling, not a deployable score, since nothing picks the passing run. Every model at or above refined 4B reaches 0.94–0.945, so it cannot separate them.
- **Budget stops** are runs that hit the tool-call or turn limit without answering. **Adversarial fails** are runs on injection, false-premise and tool-lure tasks that the agent got wrong.

### Paired differences

The same 200 tasks, compared task by task:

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

- **Portable:** parameters, weight memory, tool calls and tokens per run (from the 800 runs above), and an **estimated compute** per run of 2 × parameters × tokens. It ignores that decoding is limited by memory bandwidth and that retrieval has fixed costs, so it overstates the 4B's advantage.
- **Measured on one NVIDIA L40S (44 GB):** runs per hour and median latency, with each model served alone on the same 24 held-out tasks (6 per mode, 2 runs each) at 8 workers. Read these as ratios between models, not absolute numbers.

| Metric | 4B base | 4B SFT | 4B refined | + RPO B | 27B teacher | 27B refined teacher |
|---|---|---|---|---|---|---|
| Parameters | 4B | 4B | 4B | 4B | 27B | 27B |
| Weights in GPU memory | 8.0 GB | 8.0 GB | 8.0 GB | 8.0 GB | 18.0 GB | 18.0 GB |
| Tool calls / run | 11.11 | 4.50 | 4.50 | 4.13 | 4.44 | 3.71 |
| Tokens / run | 109.7k | 50.2k | 51.4k | 48.5k | 52.3k | 43.8k |
| Estimated compute / run | 0.88 PFLOP | 0.40 PFLOP | 0.41 PFLOP | 0.39 PFLOP | 2.83 PFLOP | 2.36 PFLOP |
| Runs / hour (L40S) | 209 | 356 | 425 | 398 | 95 | 105 |
| Median latency (L40S) | 95 s | 69 s | 54 s | 57 s | 196 s | 212 s |

<p align="center"><img src="docs/images/pass-vs-compute.svg" alt="pass@1 on core-test, with 95% confidence intervals, against estimated compute per run: the 4B student improves from base to SFT to refined at falling compute, while the 27B teacher and refined teacher sit at about six times the compute" width="720"></p>

- **The refined 4B does the same work as the refined teacher with about a sixth of the estimated compute.** On the L40S it runs 4× as many runs per hour (425 against 105) at about a quarter of the latency (54 s against 212 s), and its weights are 2.25× smaller.
- **SFT more than halves the base model's cost.** The base 4B makes 11 tool calls per run, against 4.5 after SFT, and uses 110k tokens per run, against 50k.
- **RPO B shows no measurable throughput gain** (398 runs per hour against 425), even though it makes 8% fewer tool calls on the 800-run eval. With 48 runs per model in the speed benchmark, differences of this size are noise.
- **The refined teacher uses 16% fewer tokens than the teacher** (43.8k against 52.3k), but the speed benchmark cannot separate the two.

## Setup and method

### The tasks and data

Tasks come from **ERA-Bench**. Each task is a question (or a short conversation) read as of a specific date, with a gold answer taken from source data (SEC XBRL filings, earnings-release KPIs, the agent's financial model), never from the agent's own output. Tasks are imported from the agent's gold sets, generated from templates over that data, or drafted by hand. Some are adversarial on purpose: a prompt injection planted in a document, a question with a false premise, a forecast requested in a mode that cannot give one.

| Set | Tasks | Used for |
|---|---|---|
| `core` | 300 | Everything the models learn from. Picked from the development split, balanced by mode and category |
| `core-test` | 200 | **Held out.** Picked from the test split with the same mix, never trained on, used for every number above |

Every task has one of four modes (`core-test` has 91 ask, 53 research, 30 investigate and 26 multi-turn tasks):

| Mode | What the agent must do | Example |
|---|---|---|
| **Ask** | Answer a factual question with every number cited, or decline | *Did Instacart's Q1 2026 adjusted EBITDA land above, within or below its guidance?* |
| **Research** | Report what the house model says: forecasts, scenarios, valuation, variance | *If Airbnb's take rate falls 50 bps, what happens to 2027E adjusted EBITDA?* |
| **Investigate** | Plan and run several sub-questions, then explain why | *What was TripAdvisor's adjusted EBITDA margin in Q2 2026, and is our 2027E higher or lower?* |
| **Multi-turn** | Hold a conversation: resolve references, switch modes, avoid drifting | *"What's our 2027 EBITDA estimate for Lyft?"* then *"What if take rate is 50 bps lower?"* |

The sets are defined in [`docs/bench.md`](docs/bench.md).

### Evaluation setup

| | |
|---|---|
| **Agent** | `equity-research-agent` commit `2314fd7` for every run: same loop, tools, SQL database and retrieval |
| **Runs** | 4 per task, temperature 0.2, thinking off, max 20 tool calls, max 4,000 output tokens per call |
| **Scoring** | Rule-based pass/fail on outcome and trajectory. The bench, harness and scoring are frozen: every run records the eval hash and agent commit, and the harness refuses to start from a dirty tree |
| **Serving** | vLLM, bfloat16, 32k context, one NVIDIA L40S (44 GB) for everything reported here |

The checks and metrics are in [`docs/evaluation.md`](docs/evaluation.md).

### Pipeline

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

### Glossary

| Term | Meaning |
|---|---|
| **Teacher / student** | The large model whose behavior is copied (27B) and the small model being trained (4B) |
| **Run, k** | One attempt at one task. Each task is run k times (k = 4 for results), because the agent is not deterministic |
| **pass@1, pass^4, pass@4** | Mean pass rate over runs; share of tasks where all 4 runs pass; share where at least 1 of 4 passes |
| **95% CI** | A 95% confidence interval, bootstrapped over tasks. If two models' intervals overlap heavily, the gap may be noise |
| **SFT** | Supervised fine-tuning: training the student to reproduce the teacher's successful runs |
| **Teacher fixes** | Run the student, find a step where it went wrong, and have the teacher write the step it would have taken. Training on these is the "refined" stage |
| **DPO / RPO** | Preference training. DPO teaches a model to prefer a chosen step over a rejected one. **RPO** adds an SFT term so the model does not drift away from what it already does well |
| **LoRA / QLoRA** | Training a small set of added weights instead of the whole model. QLoRA does it on a 4-bit copy of the base model, which is what lets the 27B be trained on one GPU |
| **AWQ INT4** | A way to compress a model to 4-bit weights so it fits and runs fast on one GPU. The teacher is served this way |
| **Budget stop** | A run that hit the tool-call or turn limit without producing an answer |
| **Adversarial fails** | Runs on the adversarial tasks that the agent got wrong, out of 164 such runs |

## Questions a skeptical reader might ask

**Could the test set be leaked?** Overlap was checked and reduced. 4 of the 200 test questions are identical to a training question apart from the date, 53 share company, category and period with one, and 20 of the 70 numeric gold values are also gold in a training task. The overlapping training tasks were dropped from the SFT data, and the 3 training questions closest to a test question were removed. Both sets cover the same 8 companies, though, so this shows generalization to unseen tasks, not to new companies ([limitations](#limitations)).

**Is the gain just prompt tuning?** Every model, the 4B base included, runs the agent's default prompt set, written for the 27B. Whether the agent's 4B prompt set lifts the base 4B is being tested on the same 200 tasks; the result will be added here. Until then, the SFT gain is not separated from a possible prompt effect on the base model.

**Does rule-based scoring miss answer quality?** Yes, it can. The answer-quality judge is not calibrated, so the table cannot show whether the prose of an investigate answer got better or worse. The only indirect evidence is that median answer length does not move after RPO (1,497, 1,467 and 1,446 characters for refined, RPO A and RPO B).

**Are differences of 0.03 real?** Mostly not individually. SFT over base (+0.149) and the refined teacher over the raw teacher (+0.021, interval 0.001 to 0.043) hold up. Refined over SFT (+0.029) and the teacher over SFT (+0.028) have intervals that touch zero. Read the table as ordering, not exact gaps.

**Why report pass^4 and pass@4, not just pass@1?** pass@1 is the expected success of one run. pass^4 shows consistency: the refined 4B scores 0.865 against the raw teacher's 0.825, with overlapping intervals. pass@4 only says whether any run ever solves a task, which does not separate the stronger models.

**Why does a 4B model take 54 s per run?** Not because of retrieval. In the refined 4B's runs, tools take about 3 s of the roughly 64 s a run takes on average. The rest is model time: a run averages 7.3 model calls, 55.7k input tokens and 2.0k output tokens, with 8 runs sharing the GPU and prefix caching off. How that splits between reading the context and generating was not measured.

**Is the speed comparison fair?** Each model was served alone on the GPU, on the same 24 tasks at the same concurrency. It is 48 runs per model, so small differences are noise: RPO B's 8% saving in tool calls does not show up in runs per hour. The earlier teacher evals ran 16 workers on one GPU, where a few runs timed out and were rerun at 4 workers, so their per-run times in `docs/distill_note.md` are not comparable across models.

**Why estimated compute instead of energy or dollars?** The GPU is local, so there is no price, and measured energy depends on the machine (power caps, batch size, idle draw, what else runs on the GPU). Energy was measured during the speed benchmark and dropped for that reason. Parameters, tokens and tool calls travel to any hardware.

**Why does the refined teacher use 128 quantization samples?** The original teacher's recipe uses 384, which did not fit on one GPU. The scheme, group size and skipped layers are the same, so the refined teacher's number may differ slightly from what the original recipe would give.

## Findings

1. **SFT does most of the work.** pass@1 goes from 0.728 to 0.876 and tool calls per run from 11.1 to 4.5. The SFT student is already within noise of the teacher (0.904). On consistency (pass^4) the refined 4B scores 0.865 against the raw teacher's 0.825, with overlapping intervals.
2. **Teacher corrections add about three points.** The student reaches 0.905 (+0.029, the interval touches zero), tying the raw teacher.
3. **Efficiency preference training buys efficiency, not accuracy.** RPO B makes 8% fewer tool calls at equal pass@1 (0.900 vs 0.905), but adversarial failures rise from 9 to 14 because its preference pairs had no adversarial cases.
4. **The recipe helps the teacher too.** 0.904 → 0.925, with budget stops down from 31 to 8. The teacher stays ahead of the student by 0.02 (borderline).
5. **Three preference variants did not work** and were dropped: DPO on the teacher's fixes tripled budget stops, rejection-sampling DPO gave no learning signal (margin 0.03), and correctness pairs gave a margin of 0.05. Details in [`docs/distill_note.md`](docs/distill_note.md).

## Limitations

- **One held-out set of 200 tasks.** Several intervals touch zero.
- **Same companies and question templates in training and test,** so the results do not show generalization to new companies or question styles.
- **One prompt set for every model,** the agent's 27B default, so the 4B is not evaluated with a prompt written for it.
- **Rule-based scoring only,** with no calibrated judge of answer quality.
- **Preference training drifts on safety.** The efficiency RPO models fail more adversarial runs than the model they started from. Adding adversarial pairs is the obvious fix and was left as future work.
- **Small speed benchmark** (48 runs per model) on one GPU, and a rough compute estimate.
- **The refined teacher is quantized with 128 calibration samples,** not 384.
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

### Reproducing a row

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
PYTHONPATH=training python training/final_report.py     # the quality table
```

Training pipelines are the `training/pipeline_*.sh` scripts, each resumable. The commands for everything else are in [`docs/harness.md`](docs/harness.md).
