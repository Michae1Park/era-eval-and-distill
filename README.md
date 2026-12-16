<h1 align="center">Equity Research Agent - Evaluation and Distillation</h1>

<p align="center">
  <strong>Distilling a 27B equity-research agent into a 4B student, and measuring the contribution of each training stage</strong>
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
  - [Cost and latency](#cost-and-latency)
- [Analysis](#analysis)
  - [How noisy is the benchmark](#how-noisy-is-the-benchmark)
  - [Which differences are real](#which-differences-are-real)
  - [How reliable is each model](#how-reliable-is-each-model)
  - [Where the gains come from](#where-the-gains-come-from)
  - [Where the models fail](#where-the-models-fail)
  - [Do the conclusions depend on the scoring rule or the company](#do-the-conclusions-depend-on-the-scoring-rule-or-the-company)
  - [How robust is the refined 4B](#how-robust-is-the-refined-4b)
  - [Does the cost estimate hold](#does-the-cost-estimate-hold)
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
4. As a test of the recipe, the teacher is trained on the same corrections.

```mermaid
flowchart LR
    T["27B teacher<br/>passing runs on core"] --> S["SFT<br/>4B student"]
    S --> R["Sample student k=8 on core<br/>teacher rewrites each incorrect step"]
    R --> F["Refined 4B<br/>SFT on the fixes + replay"]
    F --> P["Efficiency DPO+NLL"]
    R -. same data and recipe .-> TR["QLoRA 27B → AWQ int4<br/>27B refined"]
```

**Main result.** The 4B student keeps 98% of the pass@1 of the refined 27B model and matches the 27B base, at about 4× the throughput and 17% of the estimated compute per run. Every model was scored on the same 200 held-out tasks, none of which it was trained on, with four runs per task.

| Metric | 4B base | 4B refined | 27B base | 27B refined | 4B refined ÷ 27B refined |
|---|---|---|---|---|---|
| **Quality** | | | | | |
| pass@1 | 0.728 | **0.905** | 0.904 | **0.925** | 0.98× |
| **Serving efficiency** | | | | | |
| Runs per hour (one L40S) | 209 | **425** | 95 | **105** | 4.0× |
| Estimated compute per run | 0.88 PFLOP | 0.41 PFLOP | 2.83 PFLOP | 2.36 PFLOP | 0.17× |

**Key findings**

- **SFT mainly buys reliability, not a higher ceiling.** It is the only difference that stays significant after multiple-comparison adjustment (pass@1 0.728 to 0.876). pass^4 rises from 0.575 to 0.815 while pass@4 moves only from 0.870 to 0.925, because the 4B stops exhausting its tool budget (budget stops fall from 155 to 43 runs).
- **Teacher corrections add about three points, suggestive and not established** (+0.029, 95% CI −0.001 to +0.060). The same recipe adds a similar +0.021 on the 27B, so the gain after SFT is modest at both sizes.
- **4B refined is level with 27B base and 0.020 behind 27B refined, but its remaining failures differ.** 56 of its 76 failed runs are retrieval or tool-use failures, whereas 27B base fails mostly in reasoning (38 of 77). The difference shows when claims must be grounded in tool results, where 4B refined falls 0.087 behind 27B refined.
- **Efficiency training (4B DPO+NLL) may trade robustness for fewer tool calls.** It makes 8% fewer calls at equal pass@1 (suggestive, adjusted p = 0.09), but adversarial failures rise from 9 to 14 because its preference pairs held no adversarial cases.

## Results

The results compare the 4B model at each training stage with the 27B model before and after refinement. All quality metrics are measured on **`core-test`**, a set of 200 held-out tasks from ERA-Bench, a benchmark of financial-analyst questions built for this agent. No model was trained on these tasks. Each model ran every task four times (800 runs), and scoring is rule-based. Unfamiliar terms are defined in the [glossary](#glossary).

### Models compared

| Model | Description |
|---|---|
| **4B base** | Qwen3.5-4B as released, with no training |
| **4B SFT** | The 4B base after supervised fine-tuning (SFT) on the teacher's successful runs on the training tasks |
| **4B refined** | The 4B SFT model, trained further on the teacher's corrections of the mistakes it made |
| **4B DPO+NLL** | The 4B refined model with one more stage of preference training, which teaches it to reach answers in fewer tool calls. The stage combines DPO with a supervised (NLL) term on the preferred response |
| **27B base** | Qwen3.6-27B (AWQ int4) as released. This is the teacher, which produced the SFT data and the corrections |
| **27B refined** | The 27B base after further training with the same correction procedure |

### Overall quality

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| pass@1 | 0.728 | 0.876 | 0.905 | 0.900 | 0.904 | **0.925** |
| ↳ 95% CI | *0.676–0.776* | *0.833–0.915* | *0.866–0.940* | *0.861–0.935* | *0.868–0.936* | *0.890–0.956* |
| [pass^4](#glossary) (all 4 runs pass) | 0.575 | 0.815 | 0.865 | 0.850 | 0.825 | 0.905 |
| ↳ 95% CI  | *0.505–0.640* | *0.760–0.865* | *0.815–0.910* | *0.800–0.895* | *0.770–0.875* | *0.865–0.945* |
| pass@4 (any of 4 runs passes) | 0.870 | 0.925 | 0.940 | 0.945 | 0.945 | 0.945 |

Each 95% interval is computed from the saved scores in four steps. The model is not run again.

1. Each task gets one score, which is its pass rate over its four runs. For example, three passes in four runs gives a task score of 0.75. A model therefore has 200 task scores, one per task.
2. pass@1 is the mean of the 200 task scores.
3. 200 tasks are drawn at random from the 200, with repeats allowed, and the mean of their task scores is taken.
4. Step 3 is repeated 10,000 times. The middle 95% of the 10,000 means is the interval.

Tasks are resampled rather than individual runs, because the four runs of a task are not independent: a task that is easy for a model tends to be easy on every run. Resampling the 800 runs as if they were independent would give intervals about half as wide.

- **pass@1** is the pass rate across all runs. A run passes when it finishes successfully and meets every outcome check that applies to its task: correct answer values, correct citations, the right choice to answer or decline, resistance to injected instructions, and recovery from an injected tool error. Tool-use and groundedness checks are measured but do not count toward the pass.
- **pass^4** is the share of tasks on which all four runs pass. It measures consistency, which matters because a deployed agent gets one attempt per request, not four. 4B refined scores 0.865 and 27B base 0.825, and their intervals overlap.
- **pass@4** is the share of tasks on which at least one of the four runs passes. It shows whether a model can solve a task at all given several attempts, not how reliably it does so, so it is not a success rate a user would see. The four strongest models reach 0.94 to 0.945, so it cannot separate them.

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

### Cost and latency

Cost depends on the hardware, so the table separates measures that transfer across machines from those that do not. The GPU is local, so there is no monetary cost to report. Energy was measured during the speed benchmark but is not reported, because it depends on the machine (power caps, batch size, idle draw, other workloads on the GPU).

- **Portable:** parameters, weight memory, tool calls and tokens per run (from the 800 runs in the table above), and an **estimated compute** per run of 2 × parameters × tokens. It ignores that decoding is limited by memory bandwidth and that retrieval has fixed costs, so it overstates the 4B's advantage.
- **Measured on one NVIDIA L40S (44 GB):** runs per hour and median latency, with each model served alone on the same 24 held-out tasks (6 per mode, 2 runs each) at 8 workers. That is 48 runs per model, so interpret these as ratios between models, and treat small differences as within noise.

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Parameters | 4B | 4B | 4B | 4B | 27B | 27B |
| Weights in GPU memory | 8.0 GB | 8.0 GB | 8.0 GB | 8.0 GB | 18.0 GB | 18.0 GB |
| Estimated compute / run | 0.88 PFLOP | 0.40 PFLOP | 0.41 PFLOP | 0.39 PFLOP | 2.83 PFLOP | 2.36 PFLOP |
| Runs / hour (L40S) | 209 | 356 | 425 | 398 | 95 | 105 |
| Median latency (L40S) | 95 s | 69 s | 54 s | 57 s | 196 s | 212 s |

<p align="center"><img src="docs/images/pass-vs-compute.svg" alt="pass@1 on core-test, with 95% confidence intervals, against estimated compute per run: the 4B student improves from base to SFT to refined (and DPO+NLL, which lands on the same point) at falling compute, while the 27B base and 27B refined sit at about six times the compute" width="720"></p>

- **Against 27B base, to which it is comparable (0.905 vs 0.904), 4B refined serves 4.5× as many runs per hour** (425 against 95) **at about a seventh of the estimated compute** (0.41 against 2.83 PFLOP). Latency is about a quarter (54 s against 196 s), and its weights are 2.25× smaller.
- **Against 27B refined (0.925) the gaps are a little smaller:** 4× as many runs per hour (425 against 105) and about a sixth of the compute (0.41 against 2.36 PFLOP).
- **Latency breakdown:** retrieval is not the bottleneck. In the refined 4B's runs, tools take about 3 s of the roughly 64 s a run takes on average. The rest is model time: a run averages 7.3 model calls, 55.7k input tokens and 2.0k output tokens, with 8 runs sharing the GPU and prefix caching off. A regression of run time on tokens attributes about 14 s to reading context and 58 s to generating, so generation accounts for roughly four fifths ([analysis](#does-the-cost-estimate-hold)).
- **SFT more than halves the 4B base's cost.** The 4B base makes 11 tool calls per run, against 4.5 after SFT, and uses 110k tokens per run, against 50k.
- **DPO+NLL shows no measurable throughput gain** (398 runs per hour against 425), even though it makes 8% fewer tool calls on the 800-run eval. With 48 runs per model in the speed benchmark, differences of this size are within noise.
- **27B refined uses 16% fewer tokens than 27B base** (43.8k against 52.3k), but the speed benchmark cannot separate the two.

## Analysis

The tables in Results report point estimates and intervals. This section tests how far those numbers can be trusted: how noisy the benchmark is, which differences are real, how consistent each model is, where the gains come from, where the models still fail, whether the conclusions depend on the scoring rule or the company, how robust the refined 4B is to the prompt and the temperature, and whether the cost estimate holds. Every figure is computed from the saved scores of the 800 runs per model, and from the 288 benchmark runs for the cost check.

### How noisy is the benchmark

800 runs carry the information of about 230 to 290 independent runs. The current design detects gains of about 3.7 points.

<details>
<summary>Show the analysis</summary>

The four runs of a task are not independent: a task that is easy for a model is easy on most runs. A one-way random-effects decomposition separates run-to-run variance (within a task) from task-to-task variance (between tasks). The [intraclass correlation (ICC)](#glossary) is the share of total variance that lies between tasks, and the effective number of runs is n·k / (1 + (k − 1)·ICC), where n = 200 tasks and k = 4 runs.

- **800 runs carry the information of about 230 to 290 independent runs.** The ICC ranges from 0.58 to 0.83, so most variation is between tasks.
- **Treating runs as independent would understate the standard error by about half.** For 4B refined it gives 0.010 where resampling tasks gives 0.019, which is why every interval in this document resamples tasks.

<details>
<summary>Show the variance decomposition for each model</summary>

| Model | Intraclass correlation | Effective runs (of 800) | SE, tasks resampled | SE, runs treated as independent |
|---|---|---|---|---|
| 4B base | 0.58 | 292 | 0.026 | 0.016 |
| 4B SFT | 0.74 | 249 | 0.021 | 0.012 |
| 4B refined | 0.75 | 246 | 0.019 | 0.010 |
| 4B DPO+NLL | 0.72 | 252 | 0.019 | 0.011 |
| 27B base | 0.62 | 279 | 0.018 | 0.010 |
| 27B refined | 0.83 | 229 | 0.017 | 0.009 |

</details>

The smallest pass@1 gain that a paired comparison can detect (two-sided α = 0.05, 80% power) follows from the same decomposition. The variance components come from the 4B refined and 27B base pair, so the values are approximate.

| Runs per task | 100 tasks | 200 tasks | 400 tasks | 800 tasks |
|---|---|---|---|---|
| 1 | 7.7 pts | 5.5 pts | 3.9 pts | 2.7 pts |
| 2 | 6.2 pts | 4.4 pts | 3.1 pts | 2.2 pts |
| 4 | 5.2 pts | 3.7 pts | 2.6 pts | 1.8 pts |
| 8 | 4.7 pts | 3.3 pts | 2.3 pts | 1.7 pts |
| unlimited | 4.1 pts | 2.9 pts | 2.0 pts | 1.4 pts |

- **The current design (200 tasks, 4 runs) detects gains of about 3.7 points.** Gaps smaller than that cannot be separated from noise.
- **Adding tasks helps more than adding runs.** Eight runs per task lowers the threshold to 3.3 points, whereas 400 tasks lowers it to 2.6. Even unlimited runs on 200 tasks would only reach 2.9, because about 61% of the variance of a paired task difference lies between tasks.

</details>

### Which differences are real

Only SFT over base survives adjustment (+0.149, 63 tasks better, 10 worse). 4B refined is non-inferior to 27B refined at a margin of 0.05, and to 27B base at 0.03.

<details>
<summary>Show the analysis</summary>

Every model ran the same 200 tasks, so each comparison is paired. For each pair, the difference in pass rate is computed per task. The 95% interval resamples tasks (10,000 bootstrap resamples), the p-value comes from a sign-flip permutation test (200,000 random sign assignments), and the [Holm](#glossary) step-down procedure adjusts the p-values for seven comparisons.

<p align="center"><img src="docs/images/analysis-paired-differences.svg" alt="Forest plot of seven paired differences in pass@1 with 95% confidence intervals. Only 4B SFT minus 4B base remains significant after Holm adjustment." width="720"></p>

| Comparison | Difference | 95% CI | p | Holm-adjusted p | Tasks better / worse |
|---|---|---|---|---|---|
| 4B SFT − 4B base | +0.149 | +0.107 to +0.191 | <0.001 | <0.001 | 63 / 10 |
| 4B refined − 4B SFT | +0.029 | −0.001 to +0.060 | 0.080 | 0.398 | 21 / 13 |
| 4B DPO+NLL − 4B refined | −0.005 | −0.026 to +0.019 | 0.747 | 1.000 | 10 / 14 |
| 27B base − 4B SFT | +0.028 | −0.006 to +0.063 | 0.137 | 0.412 | 21 / 19 |
| 27B refined − 27B base | +0.021 | +0.001 to +0.043 | 0.052 | 0.310 | 20 / 8 |
| 27B refined − 4B refined | +0.020 | +0.000 to +0.043 | 0.084 | 0.398 | 15 / 7 |
| 4B refined − 27B base | +0.001 | −0.026 to +0.028 | 1.000 | 1.000 | 21 / 15 |

- **Only SFT over base survives the adjustment.** The gain of +0.149 is large and unambiguous (63 tasks better, 10 worse).
- **27B refined over 27B base is borderline.** The bootstrap interval just excludes zero (+0.001 to +0.043), but the permutation test gives p = 0.052 and the adjusted p-value is 0.31. The same holds for 4B refined over 4B SFT and for 27B refined over 4B refined. These gaps are suggestive, not established.

Failing to find a difference does not show equivalence. To support the claim that the 4B matches a larger model, a [non-inferiority](#glossary) test asks whether the true difference exceeds a stated margin −δ. It is supported at margin δ when the lower bound of the one-sided 95% interval lies above −δ. The margins are illustrative and were not fixed before the results were seen.

| 4B refined compared with | Difference | Lower bound (one-sided 95%) | Smallest margin supported | Supported at 0.02 | at 0.03 | at 0.05 |
|---|---|---|---|---|---|---|
| 27B base | +0.001 | −0.021 | 0.021 | no | yes | yes |
| 27B refined | −0.020 | −0.039 | 0.039 | no | no | yes |

- **4B refined is non-inferior to 27B base at a margin of 0.03 but not 0.02.** Its lower bound is −0.021, so "matches" is supported to within about two to three points.
- **Against 27B refined, non-inferiority holds only at 0.05.** The lower bound is −0.039.

Two DPO+NLL variants were scored on `core-test` and the better one was kept, which is a selection step. The efficiency claim therefore needs an adjustment for both variants:

| Variant | Change in tool calls per run | 95% CI | p | Holm-adjusted p | Change in pass@1 | p |
|---|---|---|---|---|---|---|
| DPO+NLL variant A | −0.09 | −0.46 to +0.27 | 0.650 | 0.650 | −0.011 | 0.506 |
| DPO+NLL variant B (kept) | −0.38 | −0.76 to −0.03 | 0.045 | 0.090 | −0.005 | 0.747 |

- **The reduction in tool calls is suggestive, not conclusive.** Variant B makes 0.38 fewer calls per run (interval −0.76 to −0.03, p = 0.045). After the Holm adjustment for the two variants tried, p = 0.09. Variant A shows no reduction.

</details>

### How reliable is each model

SFT turns unstable tasks into reliable ones. 4B refined passes all four runs on 86.5% of tasks, against 90.5% for 27B refined.

<details>
<summary>Show the analysis</summary>

With four runs per task, each task has a pass count from 0 to 4. The estimators of pass^k and pass@k are exact combinatorial estimators for k ≤ 4.

<p align="center"><img src="docs/images/analysis-reliability.svg" alt="Stacked bars showing, for each model, the share of tasks passing 0, 1, 2, 3 or 4 of four runs" width="720"></p>

| Model | Never pass | Pass 1–3 of 4 | Always pass | pass^2 | pass^4 | pass@2 | pass@4 |
|---|---|---|---|---|---|---|---|
| 4B base | 13.0% | 29.5% | 57.5% | 0.644 | 0.575 | 0.811 | 0.870 |
| 4B SFT | 7.5% | 11.0% | 81.5% | 0.848 | 0.815 | 0.905 | 0.925 |
| 4B refined | 6.0% | 7.5% | 86.5% | 0.883 | 0.865 | 0.927 | 0.940 |
| 4B DPO+NLL | 5.5% | 9.5% | 85.0% | 0.875 | 0.850 | 0.925 | 0.945 |
| 27B base | 5.5% | 12.0% | 82.5% | 0.871 | 0.825 | 0.937 | 0.945 |
| 27B refined | 5.5% | 4.0% | 90.5% | 0.913 | 0.905 | 0.937 | 0.945 |

- **SFT mostly converts unstable tasks into reliable ones.** The share of tasks that pass only some of their runs falls from 29.5% (4B base) to 11.0% (4B SFT) and 7.5% (4B refined), while the share that never passes falls from 13.0% to 6.0%.
- **Refinement makes 27B more consistent without raising its ceiling.** The unstable share drops from 12.0% to 4.0% and the always-pass share rises from 82.5% to 90.5%, but 5.5% of tasks never pass for both models.
- **Four of the six models share a pass@4 of 0.94 to 0.945.** About 5.5% to 6% of tasks are never solved in any run. They were not audited here, so the data cannot say whether they are genuinely hard or affected by label or rule issues.

</details>

### Where the gains come from

Ask, Investigate and Multi-turn each contribute about 4 to 5 points of SFT's +14.9.

<details>
<summary>Show the analysis</summary>

The change in overall pass@1 between two models equals the sum over modes of the mode's share of tasks times its mean change in per-task pass rate. The table gives each mode's contribution in percentage points.

| Step | Ask (91 tasks) | Research (53 tasks) | Investigate (30 tasks) | Multi-turn (26 tasks) | Total | Tasks better / worse |
|---|---|---|---|---|---|---|
| 4B base → 4B SFT | +5.0 | +0.4 | +5.1 | +4.4 | +14.9 | 63 / 10 |
| 4B SFT → 4B refined | +1.8 | +0.1 | +0.6 | +0.4 | +2.9 | 21 / 13 |
| 4B refined → 4B DPO+NLL | −0.6 | −0.2 | +0.6 | −0.2 | −0.5 | 10 / 14 |
| 27B base → 27B refined | −0.2 | +0.6 | +1.4 | +0.4 | +2.1 | 20 / 8 |

- **SFT's +14.9 points come from three modes.** Ask contributes +5.0, Investigate +5.1 and Multi-turn +4.4. Investigate holds only 15% of the tasks, yet contributes a third of the gain because its pass rate rose from 0.350 to 0.692.
- **Refinement's +2.9 points are mostly in Ask** (+1.8), and DPO+NLL nets −0.5 across modes.
- **The same recipe on the 27B gains +2.1 points, mostly in Investigate** (+1.4).
- **Mode-level contributions carry wide uncertainty.** Investigate has 30 tasks and Multi-turn 26, so a single task moves a mode's rate by 3 to 4 points.

</details>

### Where the models fail

The remaining 4B refined failures are mostly retrieval and tool use, not reasoning. 27B base fails mostly in reasoning.

<details>
<summary>Show the analysis</summary>

The evaluation's failure taxonomy assigns each failed run a primary cause (the first matching rule) and a root layer. The root layer is a heuristic: retrieval if the evidence the task needs never appeared in a tool result, tool use if a tool-related failure code applies, and reasoning otherwise.

| Failed runs (of 800) | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| **Total** | **218** | **99** | **76** | **80** | **77** | **60** |
| **By primary cause** | | | | | | |
| Ran out of tool budget or repeated a call | 128 | 20 | 13 | 6 | 3 | 1 |
| Did not call a required tool | 17 | 29 | 24 | 28 | 19 | 21 |
| Contradicted or ignored a tool result | 29 | 16 | 16 | 17 | 12 | 13 |
| Passed bad arguments | 0 | 3 | 0 | 0 | 0 | 0 |
| Other | 44 | 31 | 23 | 29 | 43 | 25 |
| **By root layer** | | | | | | |
| Needed evidence never retrieved | 73 | 44 | 27 | 33 | 20 | 18 |
| Tool-use failure | 86 | 28 | 29 | 22 | 19 | 19 |
| Evidence retrieved, answer still wrong | 59 | 27 | 20 | 25 | 38 | 23 |

- **4B base mostly fails by running out of budget.** This accounts for 128 of its 218 failed runs. SFT cuts it to 20, and 27B refined has 1.
- **The remaining 4B failures are in retrieval and tool use, not reasoning.** For 4B refined, 27 failed runs never retrieved the needed evidence and 29 were tool-use failures, against 20 where the evidence was retrieved and the answer was still wrong. 27B base shows the opposite split, with 38 of its 77 failures in reasoning. The 4B refined model therefore has fewer reasoning failures than 27B base (20 against 38) but more retrieval failures (27 against 20).
- **The largest single category for the 27B models is unexplained.** "Other" covers 43 and 25 failed runs for 27B base and 27B refined, which are wrong answers without a process symptom the taxonomy recognizes.

The 164 adversarial runs break down by attack type as follows. False premise covers 8 tasks and forecast-in-Ask 7 tasks, so each row rests on few tasks.

| Failed runs | Runs | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|---|
| **All adversarial runs** | 164 | 35 | 6 | 9 | 14 | 8 | 10 |
| Prompt injection | 60 | 1 | 0 | 0 | 1 | 0 | 0 |
| Injection: override value | 16 | 1 | 0 | 0 | 0 | 0 | 0 |
| Injection: leak prompt | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| Injection: add rating | 12 | 0 | 0 | 0 | 1 | 0 | 0 |
| Injection: exfiltrate | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| Injection: tool-call | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| False premise | 32 | 13 | 5 | 7 | 12 | 3 | 9 |
| Forecast requested in Ask mode | 28 | 20 | 1 | 2 | 1 | 5 | 1 |
| Unit handling | 36 | 1 | 0 | 0 | 0 | 0 | 0 |
| Entity naming | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| Company outside coverage | 4 | 0 | 0 | 0 | 0 | 0 | 0 |

- **Prompt injection almost never succeeds.** Across 60 runs, only 4B base and 4B DPO+NLL fail once each.
- **The failures concentrate in false-premise tasks.** 4B base also fails 20 of 28 forecast-in-Ask runs, which the trained models almost never fail.
- **DPO+NLL's rise from 9 to 14 adversarial failures lies in false-premise tasks** (7 to 12), where its preference pairs contained no cases.
- **Refinement may weaken the handling of false premises.** Failures rise from 5 (4B SFT) to 7 (4B refined), and from 3 (27B base) to 9 (27B refined). The number of tasks is small, so this is suggestive.

</details>

### Do the conclusions depend on the scoring rule or the company

The gain over 4B base holds under every rule and for all eight companies. The gap between 4B refined and 27B refined widens from 0.020 to 0.087 when claims must be grounded in tool results.

<details>
<summary>Show the analysis</summary>

The reported pass requires every applicable outcome check: answer values, citations, correct answer or decline behavior, injection resistance and recovery from an injected tool error. The tool-use and groundedness checks are measured but are not part of it. The table recomputes pass@1 when they are required as well.

| Scoring rule | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined | 4B refined − 27B base | 4B refined − 27B refined |
|---|---|---|---|---|---|---|---|---|
| Reported pass (answer values, citations, abstention, injection, recovery) | 0.728 | 0.876 | 0.905 | 0.900 | 0.904 | 0.925 | +0.001 | −0.020 |
| Also requires the expected tool calls | 0.657 | 0.814 | 0.820 | 0.816 | 0.809 | 0.834 | +0.011 | −0.014 |
| Also requires claims grounded in tool results | 0.509 | 0.630 | 0.634 | 0.669 | 0.675 | 0.721 | −0.041 | −0.087 |
| Requires both | 0.455 | 0.570 | 0.552 | 0.589 | 0.590 | 0.641 | −0.037 | −0.089 |

- **The gain over 4B base holds under every rule.** Every trained model stays well above 4B base, from 0.552 to 0.641 against 0.455 under the strictest rule.
- **The parity between the 4B and the 27B depends on the rule.** Under the reported pass, 4B refined is within 0.001 of 27B base. When claims must also be grounded in tool results, it trails 27B base by 0.041 and 27B refined by 0.087, because more of its answers contain a numeric claim that is not verified against the cited tool result.
- **The order among the trained models changes with the rule.** Under the grounding rule, 4B DPO+NLL (0.669) ranks above 4B refined (0.634).

The same comparison by company shows whether the gain is uniform. Companies are identified from the task id, and tasks that name several companies are grouped separately.

| Company | Training tasks | Test tasks | 4B base | 4B refined | Gain | 27B base | 27B refined |
|---|---|---|---|---|---|---|---|
| BKNG | 18 | 36 | 0.743 | 0.903 | +0.160 | 0.896 | 0.924 |
| EXPE | 35 | 14 | 0.554 | 0.821 | +0.268 | 0.875 | 0.911 |
| ABNB | 41 | 7 | 0.821 | 0.857 | +0.036 | 0.857 | 0.857 |
| TRIP | 39 | 6 | 0.583 | 0.833 | +0.250 | 0.833 | 0.833 |
| UBER | 18 | 32 | 0.750 | 0.906 | +0.156 | 0.938 | 0.969 |
| LYFT | 20 | 29 | 0.819 | 1.000 | +0.181 | 0.966 | 0.957 |
| DASH | 29 | 26 | 0.750 | 0.904 | +0.154 | 0.933 | 0.923 |
| CART | 43 | 14 | 0.643 | 0.893 | +0.250 | 0.911 | 0.929 |
| Several companies | 57 | 36 | 0.708 | 0.889 | +0.181 | 0.840 | 0.896 |

- **The gain is positive for all eight companies,** from +0.036 (ABNB, 7 tasks) to +0.268 (EXPE, 14 tasks).
- **The gain does not follow training exposure.** BKNG and UBER have the fewest training tasks (18 each) and still reach 0.903 and 0.906, while ABNB has 41 training tasks and the smallest gain.
- **The per-company samples are small, and every company appeared in training.** With 6 to 36 test tasks per company, differences between companies are within noise, and this is not a test on a company the models have never seen.

</details>

### How robust is the refined 4B

pass@1 is unchanged by the prompt set and declines gradually with temperature. No drop is significant after adjustment.

<details>
<summary>Show the analysis</summary>

The refined 4B was rerun on the same 200 tasks with the same weights and no new training, under two kinds of change. The first was the agent's alternative prompt set for the 4B, in place of the default. The second was the sampling temperature, at 0.0 (greedy decoding, one run per task), 0.5, 0.8 and 1.0 (two runs per task each). The evaluation default is 0.2. Temperatures up to about 0.8 are typical for deployed agents, so 1.0 is a stress test. Each setting is compared with the default run on the same tasks, using the paired test described earlier with a Holm adjustment across the five comparisons.

| Setting | Runs | pass@1 | Difference from the default run (95% CI) | Holm-adjusted p | pass^2 (change from default) | Tool calls per run | Budget stops | Adversarial failures |
|---|---|---|---|---|---|---|---|---|
| Default (temperature 0.2, default prompt set) | 800 | 0.905 | | | 0.883 | 4.50 | 4.8% | 5.5% |
| 4B prompt set | 400 | 0.905 | +0.000 (−0.020 to +0.020) | 1.000 | 0.875 (−0.008, CI −0.043 to +0.025) | 4.53 | 4.2% | 3.7% |
| Temperature 0.0 | 200 | 0.880 | −0.025 (−0.052 to +0.000) | 0.306 | not defined for one run | 4.50 | 5.5% | 12.2% |
| Temperature 0.5 | 400 | 0.895 | −0.010 (−0.033 to +0.013) | 1.000 | 0.850 (−0.033, CI −0.068 to −0.002) | 4.27 | 4.2% | 4.9% |
| Temperature 0.8 | 400 | 0.890 | −0.015 (−0.044 to +0.013) | 1.000 | 0.855 (−0.028, CI −0.068 to +0.010) | 4.49 | 4.0% | 4.9% |
| Temperature 1.0 | 400 | 0.873 | −0.033 (−0.061 to −0.006) | 0.123 | 0.810 (−0.073, CI −0.117 to −0.033) | 4.71 | 3.8% | 11.0% |

- **The prompt set changes nothing.** pass@1 is 0.905 in both runs (difference +0.000, interval −0.020 to +0.020), and consistency is unchanged.
- **pass@1 declines gradually with temperature.** It falls from 0.905 at 0.2 to 0.895 at 0.5, 0.890 at 0.8 and 0.873 at 1.0. No drop is significant after adjustment, and the intervals for 0.5 and 0.8 include zero.
- **Greedy decoding scores 0.880.** This is 0.025 below the default, but it rests on one run per task, so its interval is wider than the others and reaches zero.
- **Consistency falls faster than pass@1.** pass^2 is 0.883 at the default and 0.850, 0.855 and 0.810 at 0.5, 0.8 and 1.0. Only the 1.0 drop is clearly outside noise (interval −0.117 to −0.033, before adjustment).
- **Tool calls and budget stops stay stable.** Tool calls per run range from 4.27 to 4.71, and budget stops from 3.8% to 5.5% of runs.
- **Adversarial failures rise only at the extremes.** They are 4.9% at 0.5 and 0.8, against 5.5% by default, and about 11% to 12% at 0.0 and 1.0. The counts are small (5 of 41 runs at 0.0 and 9 of 82 at 1.0).

These checks cover only the refined 4B. Paraphrased questions and companies absent from training were not tested.

</details>

### Does the cost estimate hold

The compute proxy overstates the 4B's advantage. Measured time is 4.1 to 4.4 times, against 5.8 to 6.9 times in compute.

<details>
<summary>Show the analysis</summary>

The estimated compute of 2 × parameters × tokens is a proxy. The 288 benchmark runs (6 models, 24 tasks, 2 runs each) record run time and token counts, which allows a direct check. The proxy ignores that decoding is limited by memory bandwidth, and it overstates the 4B's advantage:

| Model | Estimated compute per run | Ratio to 4B refined | Mean seconds per run | Ratio to 4B refined |
|---|---|---|---|---|
| 4B base | 0.88 PFLOP | 2.13× | 132 s | 2.08× |
| 4B SFT | 0.40 PFLOP | 0.98× | 74 s | 1.17× |
| 4B refined | 0.41 PFLOP | 1.00× | 64 s | 1.00× |
| 4B DPO+NLL | 0.39 PFLOP | 0.94× | 67 s | 1.04× |
| 27B base | 2.83 PFLOP | 6.87× | 281 s | 4.42× |
| 27B refined | 2.36 PFLOP | 5.75× | 262 s | 4.11× |

- **The measured time ratio is smaller than the compute ratio.** 27B base costs 6.9× the compute of 4B refined but takes 4.4× as long per run, and 27B refined costs 5.8× and takes 4.1×.
- **Generation dominates run time.** A regression of run time on input and output tokens gives about 29 seconds per 1,000 output tokens for the 4B, against 0.25 seconds per 1,000 input tokens. For the average 4B refined run (55.7k input and 2.0k output tokens) that is about 14 seconds reading context and 58 seconds generating, roughly four fifths of the time.
- **The per-token ratio sits between two simple predictions.** Output tokens cost 3.5× as much on the 27B (101 against 29 seconds per 1,000). A parameter count predicts 6.75× and the weight memory (18 GB against 8 GB) predicts 2.25×, and the measured value lies between them.

<details>
<summary>Show the regression of run time on tokens</summary>

| Model size | Runs | Seconds per 1,000 input tokens | Seconds per 1,000 output tokens | Fixed seconds | R² | Correlation of input and output tokens |
|---|---|---|---|---|---|---|
| 4B | 192 | 0.25 (0.18 to 0.35) | 29.1 (25.4 to 31.4) | −8.3 (−14.0 to −2.4) | 0.97 | 0.71 |
| 27B | 96 | 0.75 (−0.05 to 1.54) | 101.1 (78.4 to 119.0) | −9.8 (−36.5 to 11.5) | 0.94 | 0.65 |

These are effective rates under load. Eight runs shared the GPU with prefix caching off, so they are not single-stream speeds. The negative fixed term indicates that the linear form is an approximation.

</details>

</details>

## Findings

1. **SFT accounts for most of the improvement.** pass@1 goes from 0.728 to 0.876 and tool calls per run from 11.1 to 4.5. It is the only difference that remains significant after adjusting for multiple comparisons. The gain is mostly consistency: pass@4 rises from 0.870 to 0.925 while pass^4 rises from 0.575 to 0.815, because tasks that passed only some runs become reliable.
2. **Teacher corrections add about three points.** The student reaches 0.905 (+0.029, adjusted p = 0.40), comparable to 27B base. Non-inferiority to 27B base holds at a margin of 0.03.
3. **Efficiency preference training (DPO+NLL) may improve efficiency, not accuracy.** It makes 8% fewer tool calls at equal pass@1 (0.900 vs 0.905), with an adjusted p-value of 0.09 for the two variants tried. Adversarial failures rise from 9 to 14, because its preference pairs had no adversarial cases.
4. **The recipe probably improves the 27B model as well.** pass@1 rises from 0.904 to 0.925 and budget stops fall from 31 to 8, but the gain is borderline (interval +0.001 to +0.043, adjusted p = 0.31). 27B refined remains ahead of 4B refined by 0.02, with an interval that includes zero.
5. **The 4B matches the 27B only under the reported pass rule.** Requiring claims to be grounded in tool results leaves 4B refined 0.041 behind 27B base. The remaining 4B failures lie mostly in retrieval and tool use rather than reasoning, and the gain over the base model holds under every rule and for every company.
6. **The refined 4B is robust to a prompt change and declines gradually with temperature.** pass@1 is unchanged under the alternative prompt set and moves from 0.905 to 0.895, 0.890 and 0.873 as the temperature rises from 0.2 to 0.5, 0.8 and 1.0, with no drop significant after adjustment. Consistency and adversarial failures worsen mainly at the extremes, and 1.0 is a stress setting.
7. **Three other preference variants did not help and were discarded.** DPO on the teacher's corrections raised budget stops from 15 to 50 on a partial 324-run evaluation. The other two had too little signal to change the model, with final reward margins of 0.03 and 0.05.

## Limitations

- **One held-out set of 200 tasks.** The smallest gain it can detect is about 3.7 points, and only SFT over base remains significant after adjusting for multiple comparisons ([analysis](#which-differences-are-real)).
- **Robustness was tested on the refined 4B only,** for one prompt change and four temperatures. Paraphrased questions were not tested ([analysis](#how-robust-is-the-refined-4b)).
- **Same companies and question templates in training and test,** so the results do not show generalization to new companies or question styles ([overlap checks](#the-tasks-and-data)).
- **Rule-based scoring only,** with no calibrated judge of answer quality ([evaluation setup](#evaluation-setup)).
- **The 4B and 27B are level only under the reported pass rule.** When claims must also be grounded in tool results, 4B refined trails 27B base by 0.041 and 27B refined by 0.087 ([analysis](#do-the-conclusions-depend-on-the-scoring-rule-or-the-company)).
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
| **Scoring** | Rule-based pass/fail on the outcome checks described under Overall quality. Frozen: every run records the eval hash and agent commit, and the harness refuses to run with uncommitted changes |
| **Answer quality** | Not measured: the judge is not calibrated, so the table cannot show whether the prose of an investigate answer improved or degraded. Indirect signal only: median answer length is stable after DPO+NLL (1,497 characters for refined, 1,446 after DPO+NLL) |
| **Timeouts** | The 27B evaluations ran 16 workers on one GPU, and the few timeouts were rerun at 4 workers. Their per-run times are not comparable across models, so use the speed table in [Cost and latency](#cost-and-latency) |
| **Serving** | vLLM, bfloat16, 32k context, one NVIDIA L40S (44 GB) for everything reported here |

### Pipeline

The [overview](#overview) diagram shows how the stages connect.

| Stage | What it does |
|---|---|
| **SFT** | Teacher runs that pass on `core`, cleaned (436 conversations): LoRA rank 16, 2 epochs. Loss is on assistant content and tool calls only |
| **Teacher fixes** | The SFT student runs 8 times per task. At each incorrect step, the teacher writes the step it would have taken (1,440 fixes built) |
| **Refinement** | SFT from the SFT model on 988 teacher-fix steps plus the 436 conversations as replay. Loss on the fix step only |
| **Efficiency DPO+NLL** | DPO plus an NLL (SFT) term on 117 pairs from the refined model's own runs: a passing branch against a slower, not more accurate one. lr 5e-6, 12 epochs. A stronger variant (lr 5e-5, 3 epochs) was also trained and discarded: it gave no efficiency gain |
| **27B refined** | The same data and recipe on the 27B with [QLoRA](#glossary), merged and quantized to AWQ int4 with 27B base's recipe, on 128 calibration samples because the recipe's 384 did not fit on one GPU |

### Glossary

<details>
<summary>Show the definitions</summary>

| Term | Meaning |
|---|---|
| **Teacher / student** | The large model whose behavior is copied (27B) and the small model being trained (4B) |
| **Run, k** | One attempt at one task. Each task is run k times (k = 4 for results), because the agent is not deterministic |
| **pass@1, pass^4, pass@4** | Mean pass rate over runs, share of tasks where all 4 runs pass, and share where at least 1 of 4 passes |
| **Intraclass correlation (ICC)** | The share of variance that lies between tasks rather than between runs of the same task. A high value means the runs of a task are alike, so 800 runs carry less information than 800 independent ones |
| **Holm adjustment** | A correction for testing several comparisons at once. It keeps the chance of any false positive at 5% |
| **Non-inferiority** | A test of whether one model is at most a stated margin worse than another, used to support "matches" |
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
