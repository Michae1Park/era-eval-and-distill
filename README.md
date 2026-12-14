<p align="center">
  <h1 align="center">Equity Research Agent - Evaluation and Distillation</h1>
  <p align="center">
    <strong>Distilling a 27B equity-research agent into a 4B student, and measuring the contribution of each training stage</strong>
  </p>
</p>

---

<p align="center">
  <b>Author:</b> <a href="https://mpark.dev">Michael Park</a>
</p>

---

## Contents

- [Overview](#overview)
- [Results](#results)
  - [Models compared](#models-compared)
  - [Overall quality](#overall-quality)
  - [By task type](#by-task-type)
  - [Efficiency and reliability](#efficiency-and-reliability)
  - [Paired differences](#paired-differences)
  - [Cost and latency](#cost-and-latency)
- [Findings](#findings)
- [Limitations](#limitations)
- [Setup and method](#setup-and-method)
  - [The tasks and data](#the-tasks-and-data)
  - [Evaluation setup](#evaluation-setup)
  - [Pipeline](#pipeline)
  - [Glossary](#glossary)
- [Reproducing the results](#reproducing-the-results)

---

## Overview

The [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA) is an AI financial analyst. It researches eight US travel and mobility companies, answers questions with cited evidence from SEC filings and earnings releases, builds forecasts and scenarios from its own financial model, investigates multi-part questions, and holds multi-turn conversations. It reasons only with what was public as of a chosen date, and it declines questions it cannot ground.

A large model runs this agent well but is costly to serve. This repository addresses one question: **how much of that capability can a small model learn, and what does each training stage contribute?** The large model is the **teacher** (Qwen3.6-27B) and the small model is the **student** (Qwen3.5-4B). The repository contains the evaluation and training code. The agent repository is not modified.

1. The teacher runs the agent on a set of training tasks. Its successful runs become the student's first training data (**[SFT](#models-compared)**).
2. The student then runs the same tasks. Wherever it makes an error, the teacher writes the step it should have taken. The student is trained on these corrections (**[refined](#models-compared)**).
3. A final stage teaches the student to reach answers in fewer tool calls (**[DPO+NLL](#models-compared)**).
4. As a test of the recipe, the teacher is trained on the same corrections, without the efficiency stage. This shows whether a large model also benefits.

**Main result.** The 4B student keeps 98% of the pass@1 of the refined 27B model and matches the 27B base, at about 4× the throughput and 17% of the estimated compute per run. Every model was scored on the same 200 held-out tasks, none of which it was trained on, with four runs per task.

| Metric | 4B base | 4B refined | 27B base | 27B refined | 4B refined ÷ 27B refined |
|---|---|---|---|---|---|
| **Quality** | | | | | |
| pass@1 | 0.728 | 0.905 | 0.904 | **0.925** | 0.98× |
| **Serving efficiency** | | | | | |
| Runs per hour (one L40S) | 209 | 425 | 95 | 105 | 4.0× |
| Estimated compute per run | 0.88 PFLOP | 0.41 PFLOP | 2.83 PFLOP | 2.36 PFLOP | 0.17× |

## Results

The results compare the base model, each training stage and the 27B base and 27B refined. All quality metrics are measured on **`core-test`**: 200 held-out tasks from ERA-Bench, a benchmark of financial-analyst questions built for this agent. No model was trained on these tasks, each model ran every task four times (800 runs), and scoring is rule-based. Unfamiliar terms are in the [glossary](#glossary).

### Models compared

| Model | Description |
|---|---|
| **4B base** | Qwen3.5-4B as released, with no training |
| **4B SFT** | Supervised fine-tuning (SFT): the base, fine-tuned on the teacher's successful runs on `core` |
| **4B refined** | The SFT model plus the teacher's corrections: further trained on the steps the teacher wrote for the student's own mistakes |
| **4B DPO+NLL** | The refined model, further trained to reach answers in fewer tool calls with preference training (DPO) plus an added supervised (NLL) term on the chosen response |
| **27B base** | Qwen3.6-27B (AWQ int4) as released. This is the teacher: it produced the SFT data and the corrections |
| **27B refined** | The 27B base, further trained with the same correction procedure |

### Overall quality

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| pass@1 | 0.728 | 0.876 | 0.905 | 0.900 | 0.904 | **0.925** |
| ↳ 95% CI | *0.676–0.776* | *0.833–0.915* | *0.866–0.940* | *0.861–0.935* | *0.868–0.936* | *0.890–0.956* |
| pass^4 (all 4 runs pass) | 0.575 | 0.815 | 0.865 | 0.850 | 0.825 | 0.905 |
| ↳ 95% CI  | *0.505–0.640* | *0.760–0.865* | *0.815–0.910* | *0.800–0.895* | *0.770–0.875* | *0.865–0.945* |
| pass@4 (any of 4 runs passes) | 0.870 | 0.925 | 0.940 | 0.945 | 0.945 | 0.945 |

The 95% intervals resample the 200 tasks (10,000 resamples), not the 800 runs, because the four runs of a task are not independent: a task that is easy for a model tends to be easy on every run. They therefore reflect task-to-task variation as well as run-to-run noise.

- **pass@1** is the overall pass rate across individual runs. A run passes only if it finishes successfully and satisfies every applicable rule-based check: correct fact retrieval, tool usage, answer values, citations and safety behavior.
- **pass^4** is the share of tasks for which all four runs pass. It measures consistency, which matters in deployment because a user gets one attempt, not four. 4B refined scores 0.865 against 27B base's 0.825, with overlapping intervals.
- **pass@4** is the share of tasks for which at least one of four runs passes. It measures whether the model can solve a task at all given several attempts, not how reliably it does so, so it is not a deployable success rate. Every model at or above refined 4B reaches 0.94–0.945, so it cannot separate them.

### By task type

Pass rate per run, by task mode (definitions in [The tasks and data](#the-tasks-and-data)).

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Ask | 0.791 | 0.901 | 0.940 | 0.926 | 0.967 | 0.962 |
| Research | 0.906 | 0.920 | 0.925 | 0.915 | 0.901 | 0.925 |
| Investigate | 0.350 | 0.692 | 0.733 | 0.775 | 0.675 | 0.767 |
| Multi-turn | 0.577 | 0.913 | 0.942 | 0.923 | 0.952 | 0.981 |

SFT is the large step on Investigate (0.350 to 0.692), and refinement adds most on Ask (0.901 to 0.940) and Multi-turn (0.913 to 0.942). DPO+NLL scores highest of the 4B models on Investigate (0.775), but Investigate has only 30 tasks and Multi-turn 26, so gaps of a few points on those rows are within noise.

### Efficiency and reliability

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Tool calls / run | 11.11 | 4.50 | 4.50 | 4.13 | 4.44 | 3.71 |
| Tokens / run | 109.7k | 50.2k | 51.4k | 48.5k | 52.3k | 43.8k |

Counts of runs, not tasks:

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Budget stops (of 800 runs) | 155 | 43 | 38 | 34 | 31 | 8 |
| Adversarial fails (of 164 runs) | 35 | 6 | 9 | 14 | 8 | 10 |

- **Budget stops:** runs that reach the tool-call or turn limit before producing an answer.
- **Adversarial failures:** failed runs on tasks designed to test resistance to prompt injection, false premises and misleading tool instructions.

### Paired differences

Every model ran the same 200 tasks, so comparing models task by task gives tighter intervals than the per-model intervals above, and the chart's whiskers (also per model) can overlap while a paired difference still holds.

<details>
<summary>Show the five comparisons. SFT over base and 27B refined over 27B base hold up, and the intervals for the other three include zero</summary>

| Comparison | Difference | 95% CI |
|---|---|---|
| 4B SFT − 4B base | +0.149 | +0.108 to +0.191 |
| 4B refined − 4B SFT | +0.029 | −0.001 to +0.060 |
| 27B base − 4B SFT | +0.028 | −0.006 to +0.063 |
| 27B refined − 27B base | +0.021 | +0.001 to +0.043 |
| 27B refined − 4B refined | +0.020 | 0.000 to +0.043 |

SFT over base and 27B refined over 27B base hold up, and the intervals for the other three include zero. Read the quality table as ordering, not exact gaps.

</details>

### Cost and latency

Cost depends on the hardware, so the table separates measures that transfer across machines from those that do not. The GPU is local, so there is no monetary cost to report. Energy was measured during the speed benchmark but is not reported, because it depends on the machine (power caps, batch size, idle draw, other workloads on the GPU).

- **Portable:** parameters, weight memory, tool calls and tokens per run (from the 800 runs above), and an **estimated compute** per run of 2 × parameters × tokens. It ignores that decoding is limited by memory bandwidth and that retrieval has fixed costs, so it overstates the 4B's advantage.
- **Measured on one NVIDIA L40S (44 GB):** runs per hour and median latency, with each model served alone on the same 24 held-out tasks (6 per mode, 2 runs each) at 8 workers. That is 48 runs per model, so interpret these as ratios between models, and treat small differences as within noise.

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Parameters | 4B | 4B | 4B | 4B | 27B | 27B |
| Weights in GPU memory | 8.0 GB | 8.0 GB | 8.0 GB | 8.0 GB | 18.0 GB | 18.0 GB |
| Tool calls / run | 11.11 | 4.50 | 4.50 | 4.13 | 4.44 | 3.71 |
| Tokens / run | 109.7k | 50.2k | 51.4k | 48.5k | 52.3k | 43.8k |
| Estimated compute / run | 0.88 PFLOP | 0.40 PFLOP | 0.41 PFLOP | 0.39 PFLOP | 2.83 PFLOP | 2.36 PFLOP |
| Runs / hour (L40S) | 209 | 356 | 425 | 398 | 95 | 105 |
| Median latency (L40S) | 95 s | 69 s | 54 s | 57 s | 196 s | 212 s |

<p align="center"><img src="docs/images/pass-vs-compute.svg" alt="pass@1 on core-test, with 95% confidence intervals, against estimated compute per run: the 4B student improves from base to SFT to refined (and DPO+NLL, which lands on the same point) at falling compute, while the 27B base and 27B refined sit at about six times the compute" width="720"></p>

- **Against 27B base, to which it is comparable (0.905 vs 0.904), 4B refined serves 4.5× as many runs per hour** (425 against 95) **at about a seventh of the estimated compute** (0.41 against 2.83 PFLOP). Latency is about a quarter (54 s against 196 s), and its weights are 2.25× smaller.
- **Against 27B refined (0.925) the gaps are a little smaller:** 4× as many runs per hour (425 against 105) and about a sixth of the compute (0.41 against 2.36 PFLOP).
- **Latency breakdown:** retrieval is not the bottleneck. In the refined 4B's runs, tools take about 3 s of the roughly 64 s a run takes on average. The rest is model time: a run averages 7.3 model calls, 55.7k input tokens and 2.0k output tokens, with 8 runs sharing the GPU and prefix caching off. How that splits between reading the context and generating was not measured.
- **SFT more than halves the base model's cost.** The base 4B makes 11 tool calls per run, against 4.5 after SFT, and uses 110k tokens per run, against 50k.
- **DPO+NLL shows no measurable throughput gain** (398 runs per hour against 425), even though it makes 8% fewer tool calls on the 800-run eval. With 48 runs per model in the speed benchmark, differences of this size are within noise.
- **27B refined uses 16% fewer tokens than 27B base** (43.8k against 52.3k), but the speed benchmark cannot separate the two.

## Findings

1. **SFT accounts for most of the improvement.** pass@1 goes from 0.728 to 0.876 and tool calls per run from 11.1 to 4.5. The 4B SFT model is already within the confidence interval of 27B base (0.904). On consistency (pass^4) 4B refined scores 0.865 against 27B base's 0.825, with overlapping intervals.
2. **Teacher corrections add about three points.** The student reaches 0.905 (+0.029, the interval includes zero), comparable to 27B base.
3. **Efficiency preference training (DPO+NLL) improves efficiency, not accuracy.** It makes 8% fewer tool calls at equal pass@1 (0.900 vs 0.905), but adversarial failures rise from 9 to 14 because its preference pairs had no adversarial cases. A variant with a higher learning rate performed worse: no efficiency gain (4.42 tool calls against 4.50), pass@1 0.894 and 16 adversarial failures.
4. **The recipe also improves the 27B model.** 0.904 → 0.925, with budget stops down from 31 to 8. 27B refined remains ahead of 4B refined by 0.02, with an interval that includes zero.
5. **Three other preference variants did not improve results** and were discarded. DPO on the teacher's corrections taught the model to keep calling tools: budget stops rose from 15 to 50 on a partial 324-run evaluation, and median time per run from 73 s to 179 s. Rejection-sampling DPO and DPO on correctness pairs had too little signal to change the model (final reward margins of 0.03 and 0.05).

## Limitations

- **One held-out set of 200 tasks.** Several intervals include zero ([paired differences](#paired-differences)).
- **Same companies and question templates in training and test,** so the results do not show generalization to new companies or question styles ([overlap checks](#the-tasks-and-data)).
- **Rule-based scoring only,** with no calibrated judge of answer quality ([evaluation setup](#evaluation-setup)).
- **Preference training reduces adversarial robustness.** The efficiency DPO+NLL model fails more adversarial runs than the model it started from. Adding adversarial pairs is the likely remedy and is left as future work.
- **Small speed benchmark** (48 runs per model) on one GPU, and a rough compute estimate ([cost and latency](#cost-and-latency)).
- **27B refined is quantized with 128 calibration samples,** not the 384 of 27B base's recipe, so its results may differ slightly from those of the original recipe ([pipeline](#pipeline)).
- **Forecast evaluation is in the agent repo,** not here.

The tasks, evaluation setup and training stages these findings rest on are described next.

## Setup and method

### The tasks and data

Tasks come from **ERA-Bench**. Each task is a question (or a short conversation) read as of a specific date, with a gold answer taken from source data (SEC XBRL filings, earnings-release KPIs, the agent's financial model), never from the agent's own output. Tasks are imported from the agent's gold sets, generated from templates over that data, or drafted by hand. Some are deliberately adversarial: a prompt injection planted in a document, a question with a false premise, a forecast requested in a mode that cannot give one.

| Set | Tasks | Used for |
|---|---|---|
| `core` | 300 | Everything the models learn from. Selected from the 530-task development split, balanced by mode and category |
| `core-test` | 200 | **Held out.** Selected from the 539-task test split with the same mix, never trained on, used for every number above |

Every task has one of four modes (`core-test` has 91 ask, 53 research, 30 investigate and 26 multi-turn tasks):

| Mode | What the agent must do | Example |
|---|---|---|
| **Ask** | Answer a factual question with every number cited, or decline | *Did Instacart's Q1 2026 adjusted EBITDA land above, within or below its guidance?* |
| **Research** | Report what the agent's financial model produces: forecasts, scenarios, valuation, variance | *If Airbnb's take rate falls 50 bps, what happens to 2027E adjusted EBITDA?* |
| **Investigate** | Plan and run several sub-questions, then explain why | *What was TripAdvisor's adjusted EBITDA margin in Q2 2026, and is our 2027E higher or lower?* |
| **Multi-turn** | Hold a conversation: resolve references, switch modes, stay on topic | *"What's our 2027 EBITDA estimate for Lyft?"* then *"What if take rate is 50 bps lower?"* |

**Overlap between `core` and `core-test`.** Both sets cover the same 8 companies and come from the same sources, so overlap was checked and reduced. 4 of the 200 test questions are identical to a training question apart from the date, 53 share company, category and period with one, and 20 of the 70 numeric gold values are also gold in a training task. The overlapping training tasks were dropped from the SFT data, and the 3 training questions closest to a test question were removed. This shows generalization to unseen tasks, not to new companies or question styles.

### Evaluation setup

| | |
|---|---|
| **Agent** | One pinned version of `equity-research-agent` for every run: same loop, tools, SQL database and retrieval |
| **Runs** | 4 per task, temperature 0.2, thinking off, max 20 tool calls, max 4,000 output tokens per call |
| **Scoring** | Rule-based pass/fail on outcome and trajectory. Frozen: every run records the eval hash and agent commit, and the harness refuses to run with uncommitted changes |
| **Answer quality** | Not measured: the judge is not calibrated, so the table cannot show whether the prose of an investigate answer improved or degraded. Indirect signal only: median answer length is stable after DPO+NLL (1,497 characters for refined, 1,446 after DPO+NLL) |
| **Timeouts** | The 27B evaluations ran 16 workers on one GPU, and the few timeouts were rerun at 4 workers. Their per-run times are not comparable across models, so use the speed table in [Cost and latency](#cost-and-latency) |
| **Serving** | vLLM, bfloat16, 32k context, one NVIDIA L40S (44 GB) for everything reported here |

### Pipeline

```mermaid
flowchart LR
    T["27B teacher<br/>passing runs on core"] --> S["SFT<br/>4B student"]
    S --> R["Sample student k=8 on core<br/>teacher rewrites each incorrect step"]
    R --> F["Refined 4B<br/>SFT on the fixes + replay"]
    F --> P["Efficiency DPO+NLL"]
    R -. same data and recipe .-> TR["QLoRA 27B → AWQ int4<br/>27B refined"]
```

| Stage | What it does |
|---|---|
| **SFT** | Teacher runs that pass on `core`, cleaned (436 conversations): LoRA rank 16, 2 epochs. Loss is on assistant content and tool calls only |
| **Teacher fixes** | The SFT student runs 8 times per task. At each incorrect step, the teacher writes the step it would have taken (1,440 fixes built) |
| **Refinement** | SFT from the SFT model on 988 teacher-fix steps plus the 436 conversations as replay. Loss on the fix step only |
| **Efficiency DPO+NLL** | DPO plus an NLL (SFT) term on 117 pairs from the refined model's own runs: a passing branch against a slower, not more accurate one. lr 5e-6, 12 epochs. A stronger variant (lr 5e-5, 3 epochs) was also trained and discarded: it gave no efficiency gain |
| **27B refined** | The same data and recipe on the 27B with QLoRA, merged and quantized to AWQ int4 with 27B base's recipe, on 128 calibration samples because the recipe's 384 did not fit on one GPU |

### Glossary

<details>
<summary>Show the definitions</summary>

| Term | Meaning |
|---|---|
| **Teacher / student** | The large model whose behavior is copied (27B) and the small model being trained (4B) |
| **Run, k** | One attempt at one task. Each task is run k times (k = 4 for results), because the agent is not deterministic |
| **pass@1, pass^4, pass@4** | Mean pass rate over runs, share of tasks where all 4 runs pass, and share where at least 1 of 4 passes |
| **95% CI** | A 95% confidence interval, bootstrapped over tasks. If two models' intervals overlap heavily, the gap may be within noise |
| **SFT** | Supervised fine-tuning: training the student to reproduce the teacher's successful runs |
| **Teacher fixes** | Run the student, find a step where it made an error, and have the teacher write the step it would have taken. Training on these is the "refined" stage |
| **DPO / DPO+NLL** | Preference training. DPO teaches a model to prefer a chosen step over a rejected one. **DPO+NLL** adds a negative log-likelihood (supervised) term on the chosen step so the model retains what it already does well. Also called RPO |
| **LoRA / QLoRA** | Training a small set of added weights instead of the whole model. QLoRA does it on a 4-bit copy of the base model, which is what lets the 27B be trained on one GPU |
| **AWQ INT4** | A way to compress a model to 4-bit weights so it fits and runs efficiently on one GPU. The 27B model is served this way |
| **Budget stop** | A run that hit the tool-call or turn limit without producing an answer |
| **Adversarial fails** | Runs on the adversarial tasks that the agent failed, out of 164 such runs |

</details>

## Reproducing the results

<details>
<summary>Show the commands</summary>

```bash
uv sync
CUDA_VISIBLE_DEVICES=0 vllm serve <model> --served-model-name <name> --port 8005 \
  --dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice

uv run python eval/harness/run.py --label <label> --split test \
  --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 16 \
  --set agent_repo=<path to the pinned equity-research-agent checkout> \
  generation.model=openai:<name> generation.base_url=http://localhost:8005/v1
uv run python eval/scoring/score.py results/<label>/test
PYTHONPATH=training python training/final_report.py     # the quality table
```

Training pipelines are the `training/pipeline_*.sh` scripts, each resumable.

</details>
