<h1 align="center">Equity Research Agent - Evaluation and Distillation</h1>

<p align="center">
  <strong>Distilling a 27B equity-research agent into a 4B student, and measuring the contribution of each training stage</strong>
</p>

---

<p align="center">
  <b>Author:</b> <a href="https://mpark.dev">Michael Park</a>
</p>

---

## Overview

The [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA) is an AI financial analyst for eight US travel and mobility companies. It answers questions with cited evidence from SEC filings and earnings releases, builds forecasts and scenarios from its own financial model, investigates multi-part questions, and holds multi-turn conversations. It uses only what was public as of a chosen date and declines questions it cannot ground.

A large model runs this agent well but is costly to serve. This repository addresses one question: **how much of that capability can a small model learn, and what does each training stage contribute?** The large model is the **teacher** (Qwen3.6-27B) and the small model is the **student** (Qwen3.5-4B). The agent is held fixed throughout, so only the model changes. The repository contains the evaluation and training code.

1. The teacher runs the agent on a set of training tasks. Its successful runs become the student's first training data (**[SFT](#models-compared)**).
2. The student then runs the same tasks. Wherever it makes an error, the teacher writes the step it should have taken. The student is trained on these corrections (**[refined](#models-compared)**).
3. A final stage teaches the student to reach answers in fewer tool calls (**[DPO+NLL](#models-compared)**).
4. As a test of the recipe, the teacher is trained on the same corrections.

<p align="center"><img src="docs/images/pipeline.svg" alt="Training pipeline. The 4B base becomes 4B SFT by training on the 27B base teacher's passing runs, then 4B refined by training on teacher fixes of the SFT student's mistakes, then 4B DPO+NLL by efficiency preference training. The same data and recipe applied to the 27B base give 27B refined." width="860"></p>

**What is measured.** Every result comes from running the whole agent, not the model alone. A run covers the model, the tool loop, the SQL database and the retrieval, and the same pinned agent is used for every model.

**Main result.** The 4B student keeps 98% of the pass@1 of the refined 27B model and matches the 27B base. It serves about 4× as many runs per hour as the refined 27B model, at about a quarter of its median latency. Quality is pass@1 on 200 held-out tasks with four runs each. Throughput was measured separately, with each model served alone on one L40S.

| Metric | 4B base | 4B refined | 27B base | 27B refined | 4B refined ÷ 27B refined |
|---|---|---|---|---|---|
| **Quality** | | | | | |
| pass@1 | 0.728 | **0.905** | 0.904 | **0.925** | 0.98× |
| **Serving efficiency** | | | | | |
| Runs per hour (one L40S) | 209 | **425** | 95 | **105** | 4.0× |
| Median latency per run (one L40S) | 95 s | 54 s | 196 s | 212 s | 0.25× |

**Key findings**

- **SFT gives most of the gain.** pass@1 rises from 0.728 to 0.876. It is the only difference that stays significant after multiple-comparison adjustment.
- **Teacher corrections add about three points.** The 4B reaches 0.905, level with 27B base (0.904). A [non-inferiority test](#statistical-evidence) rules out a gap larger than 0.03. The gain over SFT alone is suggestive, not established.
- **The match holds only under the [reported pass rule](#overall-quality).** Requiring numbers to [match the data they cite](#robustness-checks) leaves 4B refined 0.041 behind 27B base.
- **Efficiency training (DPO+NLL) may cut tool calls, not raise accuracy.** It makes 8% fewer calls at equal pass@1, with an [adjusted p-value](#statistical-evidence) of 0.09.

## Results

The results compare the 4B model at each training stage with the 27B model before and after refinement. All quality metrics are measured on **`core-test`**, a set of [200 held-out tasks](#the-tasks-and-data) from ERA-Bench, a benchmark of financial-analyst questions built for this agent. No model was trained on these tasks. Each model ran every task four times (800 runs), and scoring is rule-based. Unfamiliar terms are defined in the [glossary](#glossary).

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

**4B refined is level with 27B base on pass@1 and slightly behind 27B refined.**

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| [pass@1](#glossary) | 0.728 | 0.876 | 0.905 | 0.900 | 0.904 | 0.925 |
| ↳ 95% CI | *0.676–0.776* | *0.833–0.915* | *0.866–0.940* | *0.861–0.935* | *0.868–0.936* | *0.890–0.956* |
| [pass^4](#glossary) | 0.575 | 0.815 | 0.865 | 0.850 | 0.825 | 0.905 |
| ↳ 95% CI | *0.505–0.640* | *0.760–0.865* | *0.815–0.910* | *0.800–0.895* | *0.770–0.875* | *0.865–0.945* |
| [pass@4](#glossary) | 0.870 | 0.925 | 0.940 | 0.945 | 0.945 | 0.945 |

A run passes when it finishes and meets every outcome check that applies to its task. Tool-use checks and the check that numbers match the cited data are measured but not counted.

- **pass^4 is the consistency measure.** 4B refined scores 0.865 and 27B base 0.825, and their intervals overlap.
- **pass@4 cannot separate the four strongest models** (0.94 to 0.945).

<details>
<summary>What counts as a pass and how the intervals are computed</summary>

**What counts as a pass.** A run passes only if every applicable outcome check holds: correct answer values, correct citations, the right choice to answer or decline, resistance to injected instructions, and recovery from an injected tool error.

**How the 95% intervals are computed.**

1. Score each task by its pass rate over its four runs. Three passes in four runs gives 0.75.
2. Take the mean of the 200 task scores. This is pass@1.
3. Draw 200 tasks at random from the same 200, with repeats, and take the mean of their scores.
4. Repeat step 3 10,000 times. The middle 95% of the means is the interval.

The pass^4 interval works the same way, with a task score of 1 if all four runs pass and 0 otherwise.

**Why tasks, not runs.** The four runs of a task are not independent. Each task is run four times, and a run's result depends mostly on the task. A task the model finds easy passes on about 4 of 4 runs. A hard one fails on about 4 of 4. Treating the 800 runs as independent would halve the standard error for 4B refined, so the intervals resample tasks.

<div align="center">

$$\text{SE (runs)} = \sqrt{\frac{\sigma_{\text{run}}^2}{800}} = \sqrt{\frac{0.086}{800}} = 0.010$$

</div>

<div align="center">

$$\text{SE (tasks)} = \sqrt{\frac{\sigma_{\text{task}}^2}{200}} = \sqrt{\frac{0.070}{200}} = 0.019$$

</div>

where $\sigma_{\text{run}}^2 = p(1-p)$ is the variance of a single pass or fail run, with $p = 0.905$ for 4B refined, and $\sigma_{\text{task}}^2$ is the variance of the 200 task pass rates.

The task variance comes from how far each task's pass rate lies from the mean of 0.905. The table groups the 200 tasks of 4B refined by pass rate.

| Task pass rate | Tasks | Distance from mean (0.905) | Squared distance × tasks |
|---|---|---|---|
| 1.00 (4 of 4) | 173 | 0.095 | 173 × 0.0090 = 1.56 |
| 0.75 | 5 | 0.155 | 5 × 0.0240 = 0.12 |
| 0.50 | 7 | 0.405 | 7 × 0.1640 = 1.15 |
| 0.25 | 3 | 0.655 | 3 × 0.4290 = 1.29 |
| 0.00 (0 of 4) | 12 | 0.905 | 12 × 0.8190 = 9.83 |
| **Total** | 200 | | **13.94** |

The variance is 13.94 ÷ 199 = 0.070, where 199 is the 200 tasks minus one. The 12 tasks that fail all four runs supply about 70% of the total.

</details>

### Cost and latency

**4B refined serves 4.5× as many runs per hour as 27B base at about a quarter of the median latency, with comparable quality.**

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Parameters | 4B | 4B | 4B | 4B | 27B | 27B |
| Weights in GPU memory | 8.0 GB | 8.0 GB | 8.0 GB | 8.0 GB | 18.0 GB | 18.0 GB |
| Runs / hour (L40S) | 209 | 356 | 425 | 398 | 95 | 105 |
| Median latency (L40S) | 95 s | 69 s | 54 s | 57 s | 196 s | 212 s |

<p align="center"><img src="docs/images/pass-vs-latency.svg" alt="pass@1 on core-test, with 95% confidence intervals, against median latency per run: the 4B student improves from base to SFT to refined (and DPO+NLL, which lands next to it) at falling latency, while 27B base and 27B refined take 3.6 to 3.9 times as long as 4B refined" width="720"></p>

- **Models of the same size differ in speed only through the work per run.** 4B base makes about twice as many tool calls and uses about twice the tokens of the other 4B models, and takes about twice as long. The two 27B models do about the same work and take about the same time.
- **DPO+NLL shows no measurable throughput gain.** It makes 8% fewer tool calls than 4B refined ([analysis](#statistical-evidence)), but on the benchmark tasks each run wrote slightly more output tokens, and generating tokens dominates run time. The gap in runs per hour (398 against 425) is within noise.

<details>
<summary>How speed is measured and where the time goes</summary>

**Runs per hour and median latency are measured end to end,** from the question to the final answer, including model calls, tool calls and retrieval. Each model was served alone on one NVIDIA L40S (44 GB) and run on the same 24 held-out tasks (6 per mode, 2 runs each) with 8 workers, so 8 runs shared the GPU.

**How precise the latency is.** The 95% interval on median latency, from resampling the 24 tasks, is 37 to 76 s for 4B refined and 118 to 325 s for 27B base, so that gap is not noise. The intervals of 4B refined, 4B DPO+NLL and 4B SFT overlap.

**Where the time goes.** Retrieval is not the bottleneck. Tool calls account for about 3 s of 64 s, the mean run time of 4B refined. The remainder is model time, and most of it is generating output tokens. Regressing run time on the tokens a run reads (input) and writes (output) gives the coefficients below.

| Model size | Runs | Intercept, $a$ (s) | Seconds per 1,000 input tokens, $b_{\text{in}}$ | Seconds per 1,000 output tokens, $b_{\text{out}}$ | R² |
|---|---|---|---|---|---|
| 4B | 192 | −8.3 | 0.25 | 29 | 0.97 |
| 27B | 96 | −9.8 | 0.75 | 101 | 0.94 |

Run time is modeled as

<div align="center">

$$T = a + b_{\text{in}} I + b_{\text{out}} O$$

</div>

<div align="center">

$$\text{where}$$

</div>

<div align="center">

$`\begin{aligned} T &= \text{run time} \cr I &= \text{input tokens} \cr O &= \text{output tokens} \cr a &= \text{intercept} \cr b_{\text{in}} &= \text{time per input token} \cr b_{\text{out}} &= \text{time per output token} \end{aligned}`$

</div>

<div align="center">

$$\text{Time is in seconds and tokens are in thousands.}$$

</div>

For the 4B this gives

<div align="center">

$$T = -8.3 + 0.25 \times I + 29 \times O$$

</div>

Writing 1,000 tokens takes far longer than reading 1,000 on both sizes. An average 4B refined run reads 55.7k tokens and writes 2.0k, so the equation gives

<div align="center">

$$T = -8.3 + 0.25 \times 55.7 + 29 \times 2.0 \approx 63.6 \text{ s}$$

</div>

Writing contributes about 58 s and reading about 14 s, and the intercept offsets 8 s of that sum.

<div align="center">

$$R^2 = 1 - \frac{\sum_i (t_i - T_i)^2}{\sum_i (t_i - \bar{t})^2}$$

</div>

where $t_i$ is the measured run time of run $i$, $T_i$ is the time the equation predicts for it, and $\bar{t}$ is the mean measured run time. R² is the share of the variation in run time that the token counts explain.

</details>

### Efficiency and reliability

**The trained 4B models do about as much work per run as 27B base.**

| Metric | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Tool calls / run (mean) | 11.11 | 4.50 | 4.50 | 4.13 | 4.44 | 3.71 |
| Tokens / run (mean) | 109.7k | 50.2k | 51.4k | 48.5k | 52.3k | 43.8k |
| [Budget stops](#glossary) (of 800 runs) | 155 | 43 | 38 | 34 | 31 | 8 |
| [Adversarial fails](#glossary) (of 164 runs) | 35 | 6 | 9 | 14 | 8 | 10 |

- **4B base is the outlier,** with 11.11 tool calls and 109.7k tokens per run and 155 budget stops.
- **27B refined does the least work per run:** 3.71 tool calls and 43.8k tokens, which is 16% fewer tokens than 27B base.
- **27B refined also has the fewest budget stops** (8 of 800 runs, against 31 for 27B base and 38 for 4B refined).
- **Adversarial failures are low for every trained model** (6 to 14 of 164 runs), against 35 for 4B base.
- **DPO+NLL has the most adversarial failures of the trained 4B models** (14, against 9 for 4B refined). The rise is in false-premise tasks (7 to 12), and its preference-pair training data had no adversarial cases ([analysis](#failure-analysis)).

### By task type

| Pass rate per run | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|
| Ask (91 tasks) | 0.791 | 0.901 | 0.940 | 0.926 | 0.967 | 0.962 |
| Research (53) | 0.906 | 0.920 | 0.925 | 0.915 | 0.901 | 0.925 |
| Investigate (30) | 0.350 | 0.692 | 0.733 | 0.775 | 0.675 | 0.767 |
| Multi-turn (26) | 0.577 | 0.913 | 0.942 | 0.923 | 0.952 | 0.981 |

Investigate holds 15% of the tasks but contributes a third of SFT's gain. Gaps of a few points on Investigate and Multi-turn are within noise. Task modes are defined in [The tasks and data](#the-tasks-and-data).

## Analysis

### Statistical evidence

All differences below are in pass@1 unless noted.

- **SFT's gain over 4B base is clear and survives adjustment for multiple comparisons.** It is the only difference that does.
- **4B refined matches 27B base to within about 2 points and trails 27B refined by up to about 4.** Smaller gaps are hard to establish.
- **DPO+NLL's cut in tool calls is suggestive, not conclusive.**

<details>
<summary>Detectable gap, paired tests and non-inferiority</summary>

**What gap the test can detect**

- **Gaps under about 3.7 points are hard to establish.** Luck alone moves a measured gap by about 1.3 points, so a smaller real gap is easily lost in the noise.
- **The test catches a real 3.7-point gap 80% of the time and a real 2-point gap about a third of the time.** Appendix A at the end of this fold shows why.

**Paired differences**

**Only SFT's gain over 4B base stays significant after adjustment.** Each comparison subtracts one model's pass rate from the other's on every task, so a task that is hard for both models cancels out. The p-values are corrected for testing seven pairs at once. Appendix B at the end of this fold explains how.

<p align="center"><img src="docs/images/analysis-paired-differences.svg" alt="Forest plot of seven paired differences in pass@1 with 95% confidence intervals. Only 4B SFT minus 4B base remains significant after Holm adjustment." width="720"></p>

| Comparison | Difference | 95% CI | Holm-adjusted p | Tasks better / worse |
|:---:|:---:|:---:|:---:|:---:|
| 4B SFT − 4B base | +0.149 | +0.107 to +0.191 | <0.001 | 63 / 10 |
| 4B refined − 4B SFT | +0.029 | −0.001 to +0.060 | 0.398 | 21 / 13 |
| 4B DPO+NLL − 4B refined | −0.005 | −0.026 to +0.019 | 1.000 | 10 / 14 |
| 27B base − 4B SFT | +0.028 | −0.006 to +0.063 | 0.412 | 21 / 19 |
| 27B refined − 27B base | +0.021 | +0.001 to +0.043 | 0.310 | 20 / 8 |
| 27B refined − 4B refined | +0.020 | +0.000 to +0.043 | 0.398 | 15 / 7 |
| 4B refined − 27B base | +0.001 | −0.026 to +0.028 | 1.000 | 21 / 15 |

- **Three gaps are suggestive, not established:** 27B refined over 27B base, 27B refined over 4B refined, and 4B refined over 4B SFT. For the first, the interval just excludes zero (+0.001 to +0.043), but the adjusted p-value is 0.31.
- **DPO+NLL makes 8% fewer tool calls per run than 4B refined,** with an adjusted p-value of 0.09 across the two variants tried.

**Non-inferiority**

**4B refined matches 27B base to within about 2 points and trails 27B refined by up to about 4.** Finding no significant difference does not show that two models match, because a coarse benchmark misses small gaps. So the question here is how far behind the 4B could plausibly be. This is a [non-inferiority](#glossary) test, and Appendix C at the end of this fold shows how it is computed.

| 4B refined compared with | Measured gap | Worst plausible gap (95% confidence) |
|---|---|---|
| 27B base | +0.001 | −0.021 |
| 27B refined | −0.020 | −0.039 |

- **Against 27B base, the 4B is at most 2.1 points behind.**
- **Against 27B refined, the 4B is at most 3.9 points behind.**

<details>
<summary>Appendix: calculations</summary>

**Appendix A. What gap the test can detect**

Supports the 3.7-point figure in "What gap the test can detect".

**The idea.** Repeat the same comparison 100 times with fresh luck. Each repeat gives a slightly different measured gap, spread by about 1.3 points. A gap is called real only if it lands above 2.6 points, so that a true gap of zero crosses the line by luck in about 5 of 100 repeats. The figures use 4B refined against 27B base.

| True gap | Repeats that cross the 2.6-point line |
|---|---|
| 0 points | About 5 of 100 (false alarms, in both directions) |
| 2 points | About 33 of 100 |
| **3.7 points** | **80 of 100** |
| 5 points | About 97 of 100 |

**Why 3.7.** The line sits 2.6 points from zero. A true gap must lie far enough above it that 80% of the repeats clear it, which takes a further 1.1 points. So 2.6 + 1.1 = 3.7.

**The calculation**

1. **Standard error of the paired gap.** The gap varies between tasks ($\sigma_b^2$) and with run noise within tasks ($\sigma_w^2$, divided by the 4 runs per task), averaged over 200 tasks.

<div align="center">

$$\text{SE} = \sqrt{\frac{\sigma_b^2 + \sigma_w^2 / 4}{200}} = \sqrt{\frac{0.0212 + 0.0546 / 4}{200}} = 0.0132$$

</div>

2. **The multiplier.** The bar for a real gap is 1.96 standard errors, and clearing it 80% of the time takes a further 0.84. The total is 1.96 + 0.84 = 2.8 standard errors.
3. **The detectable gap.** 2.8 × 0.0132 = 0.037.

Here $\sigma_b^2 = 0.0212$ is the between-task variance of the gap and $\sigma_w^2 = 0.0546$ is the within-task variance summed over both models.

**Appendix B. Paired differences**

Supports the intervals and p-values in "Paired differences".

1. **The gap for each task.** For each of the 200 tasks, subtract one model's pass rate from the other's. The reported difference is the average of these 200 values. For 4B SFT against 4B base, SFT is better on 63 tasks and worse on 10.
2. **The 95% interval (bootstrap).** Draw 200 tasks at random from the 200, with repeats, and take the average gap. Do this 10,000 times. The middle 95% of the averages is the interval.
3. **The p-value (sign flip).** If the two models were equal, each task's gap would be as likely to be positive as negative. Flip the sign of each task's gap at random and recompute the average. Repeat 200,000 times. The p-value is the share of repeats whose gap is at least as large as the real one, in either direction.
4. **The [Holm](#glossary) adjustment.** Each test has a 5% chance of a false alarm, so across the seven tests the chance of at least one false alarm is about 30% (1 − 0.95⁷). Holm raises the p-values to correct for this. It sorts them from smallest to largest, multiplies the smallest by 7, the next by 6, and so on. For 27B refined over 27B base, the raw p-value of 0.052 is the second smallest, so it becomes 0.052 × 6 ≈ 0.31.

The 95% intervals are not corrected for the seven comparisons. Each one describes its own comparison alone, so an interval can exclude zero while its adjusted p-value stays large.

**Appendix C. Non-inferiority**

Supports the worst plausible gaps in "Non-inferiority".

1. **Resample.** As in Appendix B, resample the 200 tasks 10,000 times and compute the gap between 4B refined and 27B base each time.
2. **Find the worst plausible gap.** Sort the 10,000 gaps from lowest to highest. The 500th lowest, which is the 5th percentile, is −0.021. In 95% of the resamples the gap was −0.021 or better. We call this the worst plausible gap. It uses one end of the distribution only, because only a shortfall of the 4B matters here.
3. **Read it.** With 95% confidence, 4B refined is at most 2.1 points behind 27B base. The same steps against 27B refined give −0.039, so at most 3.9 points behind.
4. **Check round-number claims.** A claim such as "at most 3 points behind" holds when the worst plausible gap is above −0.03. The three claims below were chosen after the results were seen, so the check is exploratory.

| 4B refined compared with | At most 2 points behind? | At most 3 points behind? | At most 5 points behind? |
|---|---|---|---|
| 27B base | no | yes | yes |
| 27B refined | no | no | yes |

</details>

</details>

### Failure analysis

- **4B refined fails mostly in tool use.** 27B base fails mostly on wrong answers despite retrieved evidence.

<details>
<summary>Failure causes and adversarial runs</summary>

**How failures are classified.** Each failed run gets one primary cause (the first matching rule) and one root layer. The root layer is a heuristic: retrieval if none of the gold evidence ids appear in any tool result (which also happens when the model computes a value from other tools), tool use if a tool-related failure code applies, and a wrong answer despite retrieved evidence otherwise. Rounding-only failures would pass if a percent answer were accepted when it matches the gold value rounded to the answer's own decimals, and they are counted in their own root-layer row.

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
| Rounding only (would pass if rounded answers were accepted) | 14 | 13 | 16 | 15 | 12 | 16 |
| Needed evidence not in tool output | 66 | 32 | 11 | 19 | 10 | 4 |
| Tool-use failure | 81 | 28 | 29 | 22 | 18 | 17 |
| Evidence retrieved, answer still wrong | 57 | 26 | 20 | 24 | 37 | 23 |

- **4B base mostly fails by running out of budget** (128 of 218 runs).
- **4B refined gives fewer wrong answers than 27B base once evidence is retrieved** (20 against 37), **but fails more often in tool use** (29 against 18).
- **"Other" is the largest 27B category** (43 and 25 runs): wrong answers with no process symptom the taxonomy recognizes.

**Adversarial runs by attack type.** Each cell counts failed runs out of the runs in that row.

| Attack type | Runs | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined |
|---|---|---|---|---|---|---|---|
| **All adversarial runs** | 164 | 35 | 6 | 9 | 14 | 8 | 10 |
| Prompt injection | 60 | 1 | 0 | 0 | 1 | 0 | 0 |
| False premise | 32 | 13 | 5 | 7 | 12 | 3 | 9 |
| Forecast requested in Ask mode | 28 | 20 | 1 | 2 | 1 | 5 | 1 |
| Unit handling | 36 | 1 | 0 | 0 | 0 | 0 | 0 |

- **False premise has only 8 tasks (four runs each),** so the rise of 5 failures could come from as few as two tasks.
- **DPO+NLL's rise from 9 to 14 failures** lies in false-premise tasks (7 to 12), where its preference-pair training data had no cases.

</details>

### Robustness checks

- **4B refined's gain over 4B base holds across scoring rules, companies and temperatures.**
- **4B refined ties 27B base on answers but cites less precisely.**

<details>
<summary>Scoring and sampling checks</summary>

**Scoring rule.** The 4B matches 27B base only under the reported pass rule. The reported pass counts the outcome checks only: answer values, citations, abstention, injection and recovery. The table changes one rule at a time.

| Scoring rule | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined | 4B refined − 27B base | 4B refined − 27B refined |
|---|---|---|---|---|---|---|---|---|
| Reported pass | 0.728 | 0.876 | 0.905 | 0.900 | 0.904 | 0.925 | +0.001 | −0.020 |
| Also accepts rounded percent answers | 0.745 | 0.892 | 0.925 | 0.919 | 0.919 | 0.945 | +0.006 | −0.020 |
| Also requires numbers matching the cited data | 0.509 | 0.630 | 0.634 | 0.669 | 0.675 | 0.721 | −0.041 | −0.087 |

- **Accepting rounded percent answers changes no conclusion.** It adds about 0.02 to every model.
- **Requiring numbers to match the cited data opens a gap.** 4B refined trails 27B base by 0.041 and 27B refined by 0.087.
- **The gap is one of citation precision, not wrong answers.** The failures are mostly bookkeeping, such as derived figures stated without a calculation, claims cited to a neighboring chunk, and calculations missing the unit field the verifier requires. Part of the gap reflects the verifier's strictness.

**Sampling settings.** 4B refined holds its score across prompt sets and moderate temperatures. The checks above vary the pass rule. The checks below fix the rule and vary how 4B refined is run. The same weights were rerun on the same 200 tasks, with either the agent's alternative prompt set for the 4B or a different temperature. Each setting is compared with the default run using the paired test from [Statistical evidence](#statistical-evidence), with a Holm adjustment across the five comparisons. Temperatures up to about 0.8 are typical for deployed agents, so 1.0 is a stress test.

| 4B refined setting | Runs | pass@1 | Difference from the default run (95% CI) | Holm-adjusted p | pass^2 | Adversarial failures |
|---|---|---|---|---|---|---|
| Default (temperature 0.2, default prompt set) | 800 | 0.905 | | | 0.883 | 5.5% |
| Alternative prompt set for the 4B | 400 | 0.905 | +0.000 (−0.020 to +0.020) | 1.000 | 0.875 | 3.7% |
| Temperature 0.0 | 200 | 0.880 | −0.025 (−0.052 to +0.000) | 0.306 | n/a | 12.2% |
| Temperature 0.5 | 400 | 0.895 | −0.010 (−0.033 to +0.013) | 1.000 | 0.850 | 4.9% |
| Temperature 0.8 | 400 | 0.890 | −0.015 (−0.044 to +0.013) | 1.000 | 0.855 | 4.9% |
| Temperature 1.0 | 400 | 0.873 | −0.033 (−0.061 to −0.006) | 0.123 | 0.810 | 11.0% |

- **The prompt set changes nothing.**
- **pass@1 declines gradually with temperature but stays well above 4B base (0.728).** No drop is significant after adjustment.
- **Greedy decoding (temperature 0.0) scores 0.025 below the default.** It rests on one run per task, so its interval reaches zero.
- **Consistency falls faster than pass@1.** Only the pass^2 drop at 1.0 is clearly outside noise (interval −0.117 to −0.033, before adjustment).
- **Adversarial failures rise only at the extremes.** They reach about 11% to 12% at 0.0 and 1.0, against 5.5% by default, on small counts (5 of 41 runs at 0.0 and 9 of 82 at 1.0).

</details>

## Limitations

**What the evidence covers**

- **One held-out set of 200 tasks.** It detects gains of about 3.7 points, and only SFT over base stays significant after adjustment ([analysis](#statistical-evidence)).
- **Generalization is untested.** Training and test share companies and question templates ([overlap checks](#the-tasks-and-data)), and the robustness checks cover only the refined 4B, with no paraphrased questions ([analysis](#robustness-checks)).

**How results were measured**

- **Results are specific to this agent.** Scores measure the model inside one agent, including its tools, prompts and retrieval. A failed run can come from retrieval as well as from the model ([analysis](#failure-analysis)). The results do not show how the models compare on their own or inside a different agent.
- **Rule-based scoring only,** with no calibrated judge of answer quality ([evaluation setup](#evaluation-setup)).
- **The 4B and 27B are level only under the reported pass rule.** When numbers must also match the data they cite, 4B refined trails 27B base by 0.041 and 27B refined by 0.087 ([analysis](#robustness-checks)).
- **5.5% to 6% of tasks are never solved in any run.** They were not audited for label or rule issues (pass@4 in [overall quality](#overall-quality)).
- **Preference training reduces adversarial robustness.** The DPO+NLL model fails more adversarial runs than 4B refined. Adding adversarial pairs is the likely remedy and is left as future work.

## Setup and method

### The tasks and data

<details>
<summary>ERA-Bench tasks, the two splits and the overlap check</summary>

**Every result comes from 200 held-out tasks.** The models learn only from a separate set of 300.

| Set | Tasks | Selected from | Used for |
|---|---|---|---|
| `core` | 300 | The 530-task development split, balanced by mode and category | Training. 137 tasks gave passing teacher runs and 170 gave teacher fixes (227 in total) |
| `core-test` | 200 | The 539-task test split, with the same mix | **Held out.** Never trained on, used for every result |

**About ERA-Bench tasks**

- **Each task is a question,** or a short conversation, read as of a specific date.
- **Gold answers come from source data,** such as SEC XBRL filings, earnings-release KPIs and the agent's financial model. They never come from the agent's own output.
- **Tasks come from three places:** the agent's gold sets, templates over the source data, and hand-drafted questions.
- **Some tasks are adversarial:** a prompt injection planted in a document, a question with a false premise, or a forecast requested in a mode that cannot give one.

**Every task has one of four modes.**

| Mode | `core-test` tasks | What the agent must do | Example |
|---|---|---|---|
| **Ask** | 91 | Answer a factual question with every number cited, or decline | *Did Instacart's Q1 2026 adjusted EBITDA land above, within or below its guidance?* |
| **Research** | 53 | Report what the agent's financial model produces: forecasts, scenarios, valuation, variance | *If Airbnb's take rate falls 50 bps, what happens to 2027E adjusted EBITDA?* |
| **Investigate** | 30 | Plan and run several sub-questions, then explain why | *What was TripAdvisor's adjusted EBITDA margin in Q2 2026, and is our 2027E higher or lower?* |
| **Multi-turn** | 26 | Hold a conversation: resolve references, switch modes, stay on topic | *"What's our 2027 EBITDA estimate for Lyft?"* then *"What if take rate is 50 bps lower?"* |

**The test measures performance on unseen tasks, not on new companies or question styles.**

| Overlap with `core` | Test tasks affected |
|---|---|
| Same 8 companies and the same sources | All 200 |
| Same company, category and period as a training question | 53 of 200 |
| Question identical to a training question apart from the date | 4 of 200 |
| A numeric gold value that is also gold in a training task | 20 of 70 |

</details>

### Evaluation setup

<details>
<summary>Full agent, run settings and scoring</summary>

**Every model is evaluated inside the same full agent (model, tools, database and retrieval) with the same settings and scoring, on the same 200 tasks.**

| Setting | Value |
|---|---|
| **Agent** | One pinned version of `equity-research-agent` for every run: same loop, tools, SQL database and retrieval |
| **Runs** | 4 per task |
| **Sampling** | Temperature 0.2, thinking off |
| **Limits** | Max 20 tool calls per run, max 4,000 output tokens per call |
| **Scoring** | Rule-based pass/fail on the outcome checks described under [Overall quality](#overall-quality) |
| **Reproducibility** | Every run records the eval hash and agent commit. The harness refuses to run with uncommitted changes |
| **Serving** | vLLM, bfloat16, 32k context, one NVIDIA L40S (44 GB) for every result |

</details>

### Pipeline

<details>
<summary>Training stages and settings</summary>

| Stage | What it does | Data | Settings |
|---|---|---|---|
| **SFT** | Trains the 4B on the teacher's passing runs | 436 conversations from 137 tasks | LoRA rank 16, 2 epochs. Loss on assistant content and tool calls only |
| **Teacher fixes** | The SFT student runs each of the 300 tasks 8 times. At each incorrect step, the teacher writes the step it would have taken | 1,439 fixes from 170 tasks | None |
| **Refinement** | Trains the SFT model further on the teacher's fixes, with the SFT conversations mixed back in to keep what SFT taught | 988 fix steps from 159 tasks, plus the 436 SFT conversations | Loss on the fix step only |
| **Efficiency DPO+NLL** | DPO plus an NLL (SFT) term on pairs of the refined model's own runs. Each pair is a passing branch against a slower, not more accurate one | 117 preference pairs | Learning rate 5e-6, 12 epochs |
| **27B refined** | The same data and recipe applied to the 27B, then merged and quantized | Same as 4B refined | [QLoRA](#glossary), AWQ int4 with 27B base's recipe, 128 calibration samples |

</details>

## Glossary

<details>
<summary>The definitions</summary>

**Models and runs**

| Term | Meaning |
|---|---|
| **Teacher / student** | The 27B model whose behavior is copied, and the 4B model being trained |
| **Run, k** | One attempt at one task. Each task is run k times, because the agent is not deterministic |
| **Budget stop** | A run that hit the tool-call or turn limit without producing an answer |
| **Adversarial fails** | Failed runs on tasks that test resistance to prompt injection, false premises and misleading tool instructions, out of 164 such runs |

**Scores**

| Term | Meaning |
|---|---|
| **pass@1** | The probability that a single attempt passes, estimated as the mean pass rate over all runs |
| **pass@k** | The probability that at least one of k attempts passes, estimated as the share of tasks where any of the k runs passes. It shows whether a model can solve a task, not how reliably |
| **pass^k** | The probability that all k attempts pass, estimated as the share of tasks where all k runs pass. A deployed agent gets one attempt per request, so this shows how reliably a model succeeds |

**Statistics**

| Term | Meaning |
|---|---|
| **95% CI** | A 95% confidence interval, bootstrapped over tasks. Heavily overlapping intervals mean the gap may be within noise |
| **Holm adjustment** | A correction for testing several comparisons at once. It keeps the chance of any false positive at 5% |
| **Non-inferiority** | A test of whether one model is at most a stated margin worse than another, used to support "matches" |

**Training**

| Term | Meaning |
|---|---|
| **SFT** | Supervised fine-tuning: training the student to reproduce the teacher's successful runs |
| **Teacher fixes** | Run the student, find a step where it made an error, and have the teacher write the step it would have taken. Training on these is the "refined" stage |
| **DPO / DPO+NLL** | Preference training. DPO teaches a model to prefer a chosen step over a rejected one. **DPO+NLL** adds a negative log-likelihood (supervised) term on the chosen step so the model retains what it already does well. Also called RPO |
| **LoRA / QLoRA** | Training a small set of added weights instead of the whole model. QLoRA does it on a 4-bit copy of the base model, which is what lets the 27B be trained on one GPU |
| **AWQ INT4** | A way to compress a model to 4-bit weights so it fits and runs efficiently on one GPU. The 27B model is served this way |

</details>

## Reproducing the results

<details>
<summary>Serve, run, score and train</summary>

**Each result takes three steps: serve the model, run the evaluation, then score and build the tables.**

**Setup**

```bash
uv sync
```

**1. Serve the model**

This step requires vLLM, which is installed separately.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve <model> --served-model-name <name> --port 8005 \
  --dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice
```

**2. Run the evaluation**

`core-test.tsv` selects the 200 held-out tasks from the 539-task test split in `eval/bench/testcases/tasks/test.jsonl`.

```bash
uv run python eval/harness/run.py --label <label> --split test \
  --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 16 \
  --set agent_repo=<path to the pinned equity-research-agent checkout> \
  generation.model=openai:<name> generation.base_url=http://localhost:8005/v1
```

**3. Score and build the tables**

```bash
uv run python eval/scoring/score.py results/<label>/test
PYTHONPATH=training python training/final_report.py
```

**Training** uses the `training/pipeline_*.sh` scripts, each resumable.

</details>
