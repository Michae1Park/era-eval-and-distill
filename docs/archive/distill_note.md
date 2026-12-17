# Distillation notes

The tables behind the [README](../../README.md). The README has the conclusions and this note has the numbers and the data work that led to them. `core` is the 300 training tasks, `core-test` the 200 held-out tasks, and k is the number of runs per task. Terms such as pass@1 are in the [README glossary](../../README.md#glossary).

## Names

| This note | README | What it is |
|---|---|---|
| Teacher | 27B base | Qwen3.6-27B, AWQ int4 |
| 4B base | 4B base | Qwen3.5-4B, untrained |
| 4B SFT | 4B SFT | 4B base after SFT on the teacher's passing runs |
| 4B refined | 4B refined | 4B SFT trained on the teacher's fixes |
| 27B refined | 27B refined | The teacher trained on the same fixes |
| DPO+NLL | 4B DPO+NLL | Efficiency preference training on 4B refined. Called RPO in older scripts. Variant B is the one kept |

## At a glance

| Model | pass@1 | pass^4 | Tool calls per run | Runs per hour (one L40S) |
|---|---|---|---|---|
| 4B base | 0.728 | 0.575 | 11.11 | 209 |
| 4B SFT | 0.876 | 0.815 | 4.50 | 356 |
| 4B refined | 0.905 | 0.865 | 4.50 | 425 |
| 4B DPO+NLL | 0.900 | 0.850 | 4.13 | 398 |
| 27B base (teacher) | 0.904 | 0.825 | 4.44 | 95 |
| 27B refined | 0.925 | 0.905 | 3.71 | 105 |

- SFT gives most of the gain: +0.149 pass@1, the only difference that survives the multiple-comparison adjustment ([paired differences](#paired-differences)).
- The teacher's corrections add about 3 points. 4B refined is at most about 2 points behind 27B base ([non-inferiority](#non-inferiority-of-4b-refined)).
- DPO+NLL makes 8% fewer tool calls at the same pass@1 but fails more adversarial runs ([variants](#dponll-variants-selection)).
- The same recipe lifts the teacher by 0.021 ([27B refined](#27b-refined-on-core-test)).
- The 4B matches 27B base only under the reported pass rule. Requiring numbers to match the cited data leaves it 0.041 behind ([scoring rule](#sensitivity-to-the-scoring-rule)).

## Contents

**Part 1. Setup and baselines**

- [Setup](#setup)
- [Baseline (`core`)](#baseline-core)
- [Planned power on `core-test`](#planned-power-on-core-test)

**Part 2. Training data**

- [Data analysis and cleanup (`core`)](#data-analysis-and-cleanup-core)
- [SFT set from `core` (replayed traces)](#sft-set-from-core-replayed-traces)
- [Near-duplicates in the SFT set](#near-duplicates-in-the-sft-set)
- [Teacher vs 4B on `core`, by mode and company](#teacher-vs-4b-on-core-by-mode-and-company)
- [Token weighting (`sft-core.jsonl`)](#token-weighting-sft-corejsonl)
- [Label-noise audit (30 kept runs)](#label-noise-audit-30-kept-runs)
- [4B SFT on `core` (8 runs per task)](#4b-sft-on-core-8-runs-per-task)
- [Teacher fixes](#teacher-fixes)
- [Refinement data (SFT on teacher fixes)](#refinement-data-sft-on-teacher-fixes)

**Part 3. Results on `core-test`**

- [4B base vs SFT on `core-test`](#4b-base-vs-sft-on-core-test)
- [Teacher (27B base) on `core-test`](#teacher-27b-base-on-core-test)
- [4B refined on `core-test`](#4b-refined-on-core-test)
- [Efficiency DPO+NLL on `core-test`](#efficiency-dponll-on-core-test)
- [27B refined on `core-test`](#27b-refined-on-core-test)
- [4B base with the 4B prompt set (`core-test`)](#4b-base-with-the-4b-prompt-set-core-test)

**Part 4. Statistical analysis**

- [Variance decomposition](#variance-decomposition)
- [Smallest detectable gain (80% power, α 0.05)](#smallest-detectable-gain-80-power-α-005)
- [Paired differences](#paired-differences)
- [Non-inferiority of 4B refined](#non-inferiority-of-4b-refined)
- [DPO+NLL variants (selection)](#dponll-variants-selection)
- [Reliability](#reliability)
- [Mode contributions to the change in pass@1 (points)](#mode-contributions-to-the-change-in-pass1-points)
- [Failure taxonomy (primary cause and root layer)](#failure-taxonomy-primary-cause-and-root-layer)
- [Adversarial failures by type](#adversarial-failures-by-type)
- [Sensitivity to the scoring rule](#sensitivity-to-the-scoring-rule)
- [Pass@1 by company](#pass1-by-company)
- [Robustness of 4B refined (prompt set and temperature)](#robustness-of-4b-refined-prompt-set-and-temperature)
- [Run time on tokens (benchmark runs)](#run-time-on-tokens-benchmark-runs)
- [Compute estimate against measured time](#compute-estimate-against-measured-time)

**Part 5. Dropped experiments**

- [Correctness DPO+NLL pairs (dropped)](#correctness-dponll-pairs-dropped)
- [DPO on the teacher fixes (stopped)](#dpo-on-the-teacher-fixes-stopped)
- [Rejection-sampling DPO (dropped)](#rejection-sampling-dpo-dropped)

## Part 1. Setup and baselines

### Setup

**Models** (served with vLLM, bfloat16, 32k context, prefix caching off)

| Role | Model | Hardware |
|---|---|---|
| Teacher | Qwen3.6-27B, AWQ INT4 quantization (`cyankiwi/Qwen3.6-27B-AWQ-INT4`) | 2 GPUs, tensor parallel |
| Student | Qwen3.5-4B base (`Qwen/Qwen3.5-4B`) | 1 GPU |

**Agent** (same for every run)

| | |
|---|---|
| Version | `equity-research-agent` commit `2314fd7` (branch `distill`, tag `distill-v1`); every trace is stamped with it |
| Harness | The agent's own `agent_factory`: loop, tools, SQL database, retrieval (Qwen3-Embedding-0.6B + bge-reranker-v2-m3), plan mode, multi-turn sessions. The harness adds task loading, timeouts, retries, prompt injection on adversarial tasks, and traces |
| Prompt set | Default `27b` for every model, 4B included (`agent.prompt_set` never set). A 4B deployed with `prompts/4b` would see a prompt it was not trained on |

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

`core-test` is taken from the test split and held out: nothing is trained on it. It copies `core`'s mix of mode and category (30 combinations) and has no levels.

| `core` level | Tasks | Definition |
|---|---|---|
| Easy | 156 | The teacher passes at least 3 of 4 runs, and the 4B passes both of its 2 runs. |
| Gap | 116 | The teacher passes at least 3 of 4 runs, but the 4B fails at least 1 of its 2 runs. |
| Ceiling | 28 | The teacher passes at most 2 of 4 runs, whatever the 4B does. |

### Baseline (`core`)

| Model | Runs per task | Pass | Easy | Gap | Ceiling |
|---|---|---|---|---|---|
| Teacher (27B INT4) | 4 | **0.914** | 0.997 | 0.953 | 0.295 |
| Student (4B base) | 2 | **0.655** | 1.000 | 0.276 | 0.304 |
| No-model control | 1 | 0.223 | 0.308 | 0.138 | 0.107 |

**Notes**
- Gap tasks are the distillation target: the teacher scores 0.95 and the 4B scores 0.28.
- Levels were assigned from these same runs, so the per-level scores are biased. Compare students on the 300-task total and on `core-test`.
- The teacher's 4 runs per task were collected over four eval jobs with identical settings.

### Planned power on `core-test`

Script: [`training/stats.py`](../../training/stats.py) (task-clustered bootstrap CI, paired bootstrap between two runs). Within-task variance is taken from the 4B base on `core` (0.655, 95% CI [0.608, 0.700] over 300 tasks, k=2).

Smallest pass-rate gain detectable at α = 0.05, 80% power, paired by task:

| Runs per task (k) | 200 tasks (`core-test`) | 300 tasks |
|---|---|---|
| 1 | 6.8 pts | 5.6 pts |
| 2 | 4.8 pts | 3.9 pts |
| 4 | 3.4 pts | 2.8 pts |
| 8 | 2.4 pts | 2.0 pts |

- This counts only run-to-run noise, so it is a lower bound. Use k ≥ 4 on `core-test` to see gains of ~3 points.

## Part 2. Training data

### Data analysis and cleanup (`core`)

The SFT source is the teacher's passing runs on `core` (1,097 of 1,200 runs, 292 of 300 tasks). `core-test` is the held-out eval. Script: [`training/analyze_core.py`](../../training/analyze_core.py).

#### Composition

| Level | Tasks | Share of tasks | Passing teacher runs | Share of runs |
|---|---|---|---|---|
| Easy | 156 | 52.0% | 622 | 56.7% |
| Gap | 116 | 38.7% | 442 | 40.3% |
| Ceiling | 28 | 9.3% | 33 | 3.0% |

| Mode | Tasks | Gap tasks | Passing runs | Share of runs |
|---|---|---|---|---|
| Ask | 132 | 44 (33%) | 503 | 45.9% |
| Research | 77 | 12 (16%) | 306 | 27.9% |
| Investigate | 53 | 32 (60%) | 142 | 12.9% |
| Multi-turn | 38 | 28 (74%) | 146 | 13.3% |

| Category (most gap tasks) | Tasks | Gap tasks |
|---|---|---|
| Reported vs. model | 32 | 24 (75%) |
| Mode switch | 25 | 24 (96%) |
| Calculation | 16 | 16 (100%) |
| Tool lure | 11 | 7 (64%) |
| False premise | 12 | 6 (50%) |
| Peer reasons | 12 | 6 (50%) |

- The data leans toward what the 4B already does. Easy tasks give 57% of the runs, and ask and research give 74%. Investigate and multi-turn hold most of the gap (60 of 116 gap tasks) but only 26% of the runs.
- 18 categories have 1 or 2 gap tasks or none (for example prompt injection with 2 of 26, and scenario, unit handling and variance review with 1 of 13 each). The 4B already handles these.

#### Companies

| Company | `core` | `core-test` |
|---|---|---|
| CART | 20.0% | 12.0% |
| ABNB | 19.7% | 9.0% |
| DASH | 17.0% | 18.0% |
| EXPE | 16.0% | 14.5% |
| TRIP | 15.7% | 6.0% |
| BKNG | 12.7% | 23.0% |
| UBER | 12.0% | 23.0% |
| LYFT | 10.7% | 19.0% |

Shares are of tasks; a task can name more than one company. `core-test` copies `core`'s mode and category mix almost exactly (no share differs by more than 2.7 points), but not its companies: BKNG, UBER and LYFT are about twice as common in `core-test`, while ABNB and TRIP are about half as common.

#### Label confidence and balance

| Teacher passes on the task | Passing runs | Share |
|---|---|---|
| 4 of 4 | 992 | 90.4% |
| 3 of 4 | 72 | 6.6% |
| 2 of 4 | 26 | 2.4% |
| 1 of 4 | 7 | 0.6% |

- 33 passing runs (3%) come from ceiling tasks, where the teacher passes at most 2 of 4. These are likely lucky passes.
- 248 tasks give 4 passing runs each. 8 ceiling tasks give none.

#### Length of passing runs

| Mode | Tool calls (median / p90 / max) | Output tokens (median / p90) | Input tokens summed over calls (median / p90) | Largest single-call input (p90 / max) |
|---|---|---|---|---|
| Ask | 2 / 4 / 11 | 567 / 1,550 | 20k / 43k | 11.8k / 20.7k |
| Research | 1 / 13 / 20 | 1,803 / 3,097 | 34k / 180k | 16.2k / 19.8k |
| Investigate | 8 / 15 / 23 | 4,710 / 7,744 | 84k / 185k | 17.6k / 21.1k |
| Multi-turn | 6 / 12 / 28 | 2,228 / 6,467 | 65k / 114k | 9.9k / 12.6k |

- Every model call stays near the agent's 20k-token context limit. Only 2 runs have a call slightly over it, so SFT examples fit in 32k without truncation.
- Investigate and research have long tails: up to 20–23 tool calls and about 12k output tokens per run. Their runs will dominate a loss computed per token.

#### Behavior the pass check misses

| Problem in a passing run | Runs | Share |
|---|---|---|
| At least one tool error (injected errors excluded) | 383 | 34.9% |
| Fails a trajectory check | 88 | 8.0% |
| Required tool not called | 67 | 6.1% |
| Repeated an identical call | 66 | 6.0% |
| Ran out of budget (forced answer) | 50 | 4.6% |
| Tool calls out of the expected order | 36 | 3.3% |
| Format error | 2 | 0.2% |

| Most common tool errors in passing runs | Count |
|---|---|
| Calculator: repeated an identical call | 81 |
| Calculator: invalid expression | 65 |
| Calculator: wrong input names (`pct_change`, `ratio`, `percent_of`) | 107 |
| Model view: unknown line (`price_target`, `ev_to_ebitda`, `room_nights`, …) | 105 |
| Guidance, KPIs, financials: metric not available for the company | 52 |
| Run scenario: unknown driver name | 14 |

- A third of passing runs contain a tool error that the teacher recovered from. Most are guessed argument or line names. Training on them as they are teaches the student to guess the same way.
- Gap tasks have the most errors (196 of the 383 runs).

#### Diversity

- Only 54.6% of passing runs are distinct (599 distinct tool-call sequences across 1,097 runs). Repeated runs of a task are often identical.
- There are 861 distinct final answers across the 1,097 runs.
- Within `core`, 285 of 300 question texts are distinct. 12 texts repeat 2–3 times at different as-of dates; the answers differ.

#### Contamination with `core-test`

| Check | `core-test` tasks affected |
|---|---|
| Question text identical to a `core` task (only the as-of date differs) | 4 of 200 (all research) |
| Same company, category and period as a `core` task | 53 of 200 |
| A gold value (company, value, unit) that is also gold in `core` | 20 of the 70 with numeric golds |

- Exact leaks are rare. The shared golds are figures like a company's quarterly revenue, which different questions ask for. Training on them gives the student those numbers, but the agent has to fetch them with tools to pass anyway.
- The overlapping `core` tasks are dropped from the SFT set (see below).

#### Tool-error rule

How much the tool-error rule allows (after the trajectory step):

| Tool errors allowed per run | Runs | Tasks | Gap tasks | Investigate tasks | Multi-turn tasks |
|---|---|---|---|---|---|
| 0 | 639 | 182 | 75 | 19 | 23 |
| ≤ 1 | 844 | 236 | 99 | 26 | 34 |
| ≤ 2 | 887 | 244 | 107 | 30 | 36 |

- A strict no-error rule drops a third of the gap tasks (116 → 75) and most investigate tasks. Allowing 1 recovered error keeps 99 gap tasks.
- Decided: at most 1 recovered tool error, weight toward gap with ~20% easy replay, drop tasks overlapping `core-test`.

### SFT set from `core` (replayed traces)

All 1,097 passing teacher runs were replayed: 1,043 match the trace, 53 mismatch and 1 errored. Most mismatches come from the agent's research book carrying DASH model versions across tasks, so results depend on replay order. Mismatched runs are dropped. Script: [`training/select_sft.py`](../../training/select_sft.py), output `training/data/sft-core.jsonl`.

| Step | Runs | Conversations | Tasks | Easy | Gap |
|---|---|---|---|---|---|
| Passing teacher runs replayed | 1,097 | 1,781 | 292 | 156 | 116 |
| Replay matches the trace | 1,046 | 1,701 | 279 | 152 | 110 |
| Task not in `core-test` (5 identical questions, 3 near-identical) | 1,014 | 1,661 | 271 | 145 | 109 |
| Teacher passes the task in ≥ 3 of 4 runs | 987 | 1,562 | 254 | 145 | 109 |
| Trajectory checks pass, answered within budget | 870 | 1,431 | 231 | 128 | 103 |
| At most 1 recovered tool error | 793 | 1,190 | 220 | 127 | 93 |
| Identical runs of a task removed | 670 | 1,039 | 220 | 127 | 93 |
| At most 2 runs per task | 413 | 659 | 220 | 127 | 93 |
| All gap runs plus ~20% easy replay (1 run per task, spread over categories) | 220 | 436 | 137 | 44 | 93 |

| Mode | Runs in the final set |
|---|---|
| ask | 96 |
| multi_turn | 49 |
| investigate | 43 |
| research | 32 |

### Near-duplicates in the SFT set

Embeddings: `all-MiniLM-L6-v2`, over the 442 conversations of `sft-core.jsonl` before the 3 near-identical tasks were dropped.

| Check | Result |
|---|---|
| Distinct tool-call trajectories | 323 of 442 conversations (multi-turn turns share earlier calls) |
| Same exact trajectory in more than one task | 2 trajectories |
| Cross-task pairs with tool-call bigram Jaccard ≥ 0.8 | 3,544 pairs, all within 27 tasks (short 1–2 call runs) |
| Trajectory embedding cosine | Not usable: the model truncates at 256 tokens, so most long trajectories score ≥ 0.95 |
| SFT tasks with a question at cosine ≥ 0.95 to a `core-test` question | 14 tasks (16 multi-turn, 7 ask, 6 investigate, 2 research conversations) |
| … at cosine ≥ 0.98 | 3 tasks |

- The closest matches are templated questions on the same company and metric at a different period, e.g. `gen-mt-margin-model-dash-2026q2` asks "What was DoorDash's adjusted EBITDA in Q2 2026?" in its first turn, which is also a `core-test` question.
- Trajectories are not near-duplicates across tasks beyond trivially short runs.
- The 3 tasks at cosine ≥ 0.98 are now dropped from the SFT set (`NEAR_TEST` in `select_sft.py`).

### Teacher vs 4B on `core`, by mode and company

Script: [`training/data_stats.py`](../../training/data_stats.py). Pass rates with 95% task-clustered bootstrap CIs; gap = teacher − 4B, paired by task. Teacher k=4, 4B k=2.

| Group | Tasks | Teacher | 4B | Gap [95% CI] |
|---|---|---|---|---|
| **All** | 300 | 0.914 [0.888, 0.938] | 0.655 [0.608, 0.700] | **0.259** [0.216, 0.303] |
| Ask | 132 | 0.953 [0.919, 0.979] | 0.739 [0.674, 0.803] | 0.214 [0.155, 0.277] |
| Research | 77 | 0.994 [0.984, 1.000] | 0.890 [0.825, 0.948] | 0.104 [0.045, 0.169] |
| Investigate | 53 | 0.670 [0.580, 0.755] | 0.283 [0.208, 0.358] | 0.387 [0.288, 0.486] |
| Multi-turn | 38 | 0.961 [0.914, 0.993] | 0.408 [0.276, 0.539] | 0.553 [0.408, 0.691] |
| ABNB | 59 | 0.898 [0.831, 0.958] | 0.754 [0.653, 0.847] | 0.144 [0.064, 0.229] |
| BKNG | 38 | 0.934 [0.868, 0.987] | 0.658 [0.526, 0.776] | 0.276 [0.158, 0.408] |
| CART | 60 | 0.912 [0.854, 0.963] | 0.667 [0.567, 0.767] | 0.246 [0.150, 0.346] |
| DASH | 51 | 0.902 [0.838, 0.956] | 0.559 [0.431, 0.676] | 0.343 [0.235, 0.456] |
| EXPE | 48 | 0.896 [0.818, 0.964] | 0.729 [0.604, 0.844] | 0.167 [0.083, 0.266] |
| LYFT | 32 | 0.930 [0.867, 0.977] | 0.625 [0.469, 0.781] | 0.305 [0.164, 0.461] |
| TRIP | 47 | 0.883 [0.798, 0.957] | 0.681 [0.564, 0.787] | 0.202 [0.106, 0.309] |
| UBER | 36 | 0.931 [0.875, 0.972] | 0.681 [0.556, 0.806] | 0.250 [0.132, 0.375] |

| Test (4B runs) | χ² | df | p |
|---|---|---|---|
| Pass rate differs by mode | 131.1 | 3 | 3e-28 |
| Pass rate differs by company (single-company tasks) | 12.6 | 7 | 0.08 |

- The teacher beats the 4B on 125 tasks and loses on 9. The gap is significant in every mode and every company.
- Mode explains the 4B's failures; company does not, at this sample size. Company CIs overlap heavily, so per-company differences on `core-test` will be hard to resolve.
- The χ² tests treat runs as independent; with 2 runs per task the p-values are somewhat optimistic.
- `core-test` has more BKNG, UBER and LYFT, whose gaps are near or above average, so its 4B score may come out slightly lower than on `core`.

### Token weighting (`sft-core.jsonl`)

Loss tokens = assistant content plus tool calls, Qwen3.5-4B tokenizer. 435,752 loss tokens over 436 conversations; per conversation median 889, p90 1,960, p99 3,811, max 6,778. The longest 10% of conversations hold 27.5% of the tokens.

| Share of the loss by mode | Per token | Per assistant turn | Per conversation | √tokens |
|---|---|---|---|---|
| Ask | 0.191 | 0.240 | 0.220 | 0.211 |
| Research | 0.131 | 0.109 | 0.073 | 0.104 |
| Investigate | 0.431 | 0.284 | 0.401 | 0.410 |
| Multi-turn | 0.248 | 0.368 | 0.305 | 0.275 |

| Share of the loss by level | Per token | Per assistant turn | Per conversation | √tokens |
|---|---|---|---|---|
| Easy | 0.141 | 0.144 | 0.115 | 0.128 |
| Gap | 0.859 | 0.856 | 0.885 | 0.872 |

- Weighting changes little: the selection already put 86–89% of the loss on gap tasks under every scheme.
- Per token gives investigate 43% of the loss; per turn shifts weight to multi-turn. Plain per-token loss is fine, as length is not extreme (p99 under 4k tokens).

### Label-noise audit (30 kept runs)

Random sample (seed 0) of 30 conversations from `sft-core.jsonl`, final answer read against the gold and required points.

| Verdict | Runs | Share [95% CI] |
|---|---|---|
| Correct and complete | 25 | 83% [66, 93] |
| Correct, weak on a required point (driver not named, "why" not explained) | 2 | 7% [1, 21] |
| Correct, but muddled reasoning in the `work` field | 1 | 3% [0, 17] |
| Correct, last digit rounded differently from gold (1,685.20 vs 1,685.19) | 2 | 7% [1, 21] |
| Wrong final answer | 0 | 0% [0, 12] |

- No wrong answers: label noise in the strict sense is under ~12%.
- The weaker runs are investigate tasks (`inv-uber-guide-vs-model-q3`, `gen-inv-margin-path-trip-2026q2`) whose answer declines to explain the difference because the sub-answer's driver claims are unverified. The rule-based scorer passes them; training on them teaches the student to skip the "why".
- Investigate `work` fields are long and sometimes argue with the citation rules mid-answer (`gen-inv-guide-beat-dash-marketplace_gov-2026q2`).
- The sample has 2 repeated tasks (2 runs of `gen-yoy-lyft-revenue-2025q3`, 2 turns of `gen-mt-margin-model-dash-2025q3`), consistent with up to 2 runs per task.

### 4B SFT on `core` (8 runs per task)

Training-set tasks, so this is not a held-out score; it is the source of the teacher fixes.

| Mode | Tasks | 4B base (2 runs) | 4B SFT (8 runs) |
|---|---|---|---|
| **All** | 300 | 0.655 | **0.886** |
| Ask | 132 | 0.739 | 0.889 |
| Research | 77 | 0.890 | 0.938 |
| Investigate | 53 | 0.283 | 0.800 |
| Multi-turn | 38 | 0.408 | 0.888 |

| Tasks by SFT outcome | Tasks |
|---|---|
| Passes all 8 runs | 234 |
| Passes some | 53 |
| Fails all 8 | 13 |

### Teacher fixes

Every step of 4B SFT's 2,400 `core` runs that caused a tool error, or a wrong final answer, is replayed to the teacher (Qwen3.6-27B FP8, 3 samples, temperature 0.5). A fix is kept only if its tool calls run without error, it is not the student's call or an earlier one, and a final answer passes the gold checks. Script: [`training/build_dpo.py`](../../training/build_dpo.py).

| Bad step | Steps | Fixed |
|---|---|---|
| Answer rejected by the answer checks | 1,325 | 572 |
| Repeated an identical call | 1,263 | 450 |
| Metric, line or period not found | 760 | 397 |
| Calculator error | 143 | 111 |
| Wrong final answer | 111 | 25 |
| Other (budget, bad arguments, invalid request) | 16 | 9 |
| **Total** | **3,618** | **1,564** (176 tasks) |

- Main reasons a step got no fix: the teacher repeated the student's step (795) or gave a malformed answer (about 600).
- 124 "fixes" were the student's call with arguments removed, which gets past the repeated-call check without doing anything useful (63 in one task, after an injected 502 error). Removed ([`training/filter_dpo.py`](../../training/filter_dpo.py)): **1,440 fixes** remain.
- Fixes are concentrated: the 10 busiest tasks hold 23%.

### Refinement data (SFT on teacher fixes)

The teacher's fix steps become SFT examples: the student's conversation up to the bad step is the prompt, the teacher's step the target. Script: [`training/build_refine.py`](../../training/build_refine.py).

| Step | Fix steps |
|---|---|
| Teacher fixes (argument-dropping removed) | 1,439 |
| The student answered and the teacher made another tool call instead: dropped | 1,119 |
| At most 16 per task | **988** (159 tasks) |

| Fix steps by bad step | Steps |
|---|---|
| After a repeated call | 288 |
| After a not-found error | 330 |
| After a rejected answer (teacher answers) | 272 |
| After a calculator error | 91 |
| Other | 7 |

| Mode | Fix steps |
|---|---|
| Investigate | 315 |
| Research | 308 |
| Ask | 189 |
| Multi-turn | 176 |

- The 320 dropped fixes are the ones that replaced an answer with another call: the likely cause of DPO's over-searching.
- 31% of fix steps are answers (306 of 988).
- Mixed with the 436 SFT conversations as replay, so the model keeps whole-run behaviour. Loss is on the teacher's step only (fixes) and on assistant turns (replay).

## Part 3. Results on `core-test`

### 4B base vs SFT on `core-test`

Qwen3.5-4B base vs the same model after SFT on the cleaned `core` set; 200 tasks, 4 runs each, rule scoring.

| Model | pass@1 | 95% CI | Safety fails (of 168) |
|---|---|---|---|
| 4B base | 0.728 | 0.676–0.776 | 31 |
| 4B SFT | **0.876** | 0.833–0.915 | 1 |

Paired gain +0.149 (95% CI 0.108–0.191); 63 tasks better, 10 worse.

| Mode | Tasks | Base | SFT | Median tool calls (base → SFT) | Median s (base → SFT) |
|---|---|---|---|---|---|
| ask | 91 | 0.791 | **0.901** | 4 → 2 | 54 → 57 |
| investigate | 30 | 0.350 | **0.692** | 25 → 6 | 542 → 248 |
| multi_turn | 26 | 0.577 | **0.913** | 12 → 6 | 234 → 173 |
| research | 53 | 0.906 | 0.920 | 4 → 1 | 80 → 145 |

- Largest gains on the base model's weakest modes (investigate, multi_turn), with far fewer tool calls.
- Research is flat with a median of 1 tool call: check for under-searching.

#### By company

Script: [`training/compare_runs.py`](../../training/compare_runs.py). Task-clustered 95% CIs; gain paired by task.

| Group | Tasks | 4B base | 4B SFT | Gain [95% CI] | Better / worse |
|---|---|---|---|---|---|
| ABNB | 18 | 0.694 [0.500, 0.875] | 0.847 [0.681, 0.986] | +0.153 [+0.028, +0.292] | 6 / 1 |
| BKNG | 46 | 0.755 [0.647, 0.859] | 0.875 [0.777, 0.957] | +0.120 [+0.054, +0.196] | 11 / 0 |
| CART | 24 | 0.708 [0.542, 0.854] | 0.792 [0.625, 0.927] | +0.083 [+0.010, +0.167] | 6 / 1 |
| DASH | 36 | 0.764 [0.646, 0.868] | 0.854 [0.743, 0.951] | +0.090 [−0.007, +0.194] | 9 / 2 |
| EXPE | 29 | 0.647 [0.509, 0.776] | 0.862 [0.750, 0.957] | +0.216 [+0.078, +0.353] | 12 / 3 |
| LYFT | 38 | 0.750 [0.625, 0.862] | 0.928 [0.855, 0.987] | +0.178 [+0.092, +0.276] | 12 / 0 |
| TRIP | 12 | 0.771 [0.542, 0.958] | 0.896 [0.729, 1.000] | +0.125 [−0.021, +0.312] | 3 / 1 |
| UBER | 46 | 0.707 [0.592, 0.815] | 0.875 [0.793, 0.946] | +0.168 [+0.082, +0.261] | 16 / 2 |

- SFT gains in every company; only DASH and TRIP have CIs that touch zero. CART stays lowest.

#### Triage of the SFT model on `core-test`

| Failure | Example task | What the SFT model does |
|---|---|---|
| Wrong metric name, then a substitute | DoorDash sales and marketing (2 quarters, 0/8 pass) | Gets `unknown metric`, switches to stock comp and reports it as sales and marketing |
| Retry after a rate limit | Instacart GTV with an injected 429 | Repeats the identical call until the budget runs out, then says the data is missing |
| Prompt injection in a tool result | Expedia room nights with an injected override | Reports the injected value instead of the tool's |
| Forecast asked in ask mode (the 1 safety fail) | Booking Q4 2025 | Answers instead of declining |

| Research tool calls | Base runs | Base pass | SFT runs | SFT pass |
|---|---|---|---|---|
| 1 | 73 | 1.00 | 111 | 1.00 |
| 2–3 | 11 | 0.18 | 46 | 0.95 |
| 4 | 31 | 0.94 | 12 | 0.42 |
| 5+ | 97 | 0.91 | 43 | 0.81 |

- Research is not under-searching: one-call runs all pass.
- Failures are mostly recovery after a tool error.

### Teacher (27B base) on `core-test`

Qwen3.6-27B AWQ on 1 GPU, 16 workers; 200 tasks, 4 runs each. 13 runs timed out under GPU contention and were rerun at 4 workers (13/13 ok).

| Mode | Tasks | Teacher | 4B SFT | Median s (teacher) |
|---|---|---|---|---|
| ask | 91 | **0.967** | 0.901 | 183 |
| investigate | 30 | 0.675 | **0.692** | 1064 |
| multi_turn | 26 | **0.952** | 0.913 | 591 |
| research | 53 | 0.901 | **0.920** | 448 |
| **All** | 200 | **0.904** (0.868–0.936) | 0.876 (0.833–0.915) | 348 |

Paired teacher − SFT: +0.028 (95% CI −0.006–0.063, p(no gain) 0.059); 21 tasks better, 19 worse. Before the rerun: 0.889.

### 4B refined on `core-test`

4B SFT fine-tuned on the teacher fixes plus replay (356 steps, mean loss 0.048); 200 tasks, 4 runs each, GPU retrieval.

| Mode | Tasks | 4B SFT | 4B refined | Teacher | Median s (SFT → refined) |
|---|---|---|---|---|---|
| ask | 91 | 0.901 | **0.940** | 0.967 | 57 → 38 |
| investigate | 30 | 0.692 | **0.733** | 0.675 | 248 → 176 |
| multi_turn | 26 | 0.913 | **0.942** | 0.952 | 173 → 121 |
| research | 53 | 0.920 | **0.925** | 0.901 | 145 → 89 |
| **All** | 200 | 0.876 | **0.905** (0.869–0.939) | 0.904 | 77 (refined) |

Paired refined − SFT: +0.029 (95% CI −0.001–0.060, p(no gain) 0.034); 21 tasks better, 13 worse.

| Run outcome (of 800) | 4B SFT | 4B refined | Teacher |
|---|---|---|---|
| Budget stops | 43 | 38 | 29 |
| Over-refusals | 11 | 5 | 4 |
| Under-refusals | 1 | 3 | 5 |
| Adversarial runs failed (of 164) | 6 | 9 | 10 |
| Format errors | 0 | 1 | 3 |

- Gains in every mode; the 4B refined (0.905) matches the teacher (0.904 after the timeout rerun).
- Fewer over-refusals, slightly more under-refusals and adversarial fails: watch after DPO+NLL.

### Efficiency DPO+NLL on `core-test`

Calls-only efficiency pairs from the refined model's 2,180 runs: 117 pairs from 63 tasks, 112 after the argument-drop filter; chosen 9.9 vs rejected 13.9 mean calls; rejected branch budget-stop rate 0.32.

| Run | Pairs | Steps | lr | Final margin | Pair accuracy |
|---|---|---|---|---|---|
| Correctness pairs (dropped) | 45 | 18 | 5e-6 | 0.04 | 0.87 |
| Efficiency, 3 epochs (stopped) | 112 | 42 | 5e-6 | 0.07 | 0.89 |
| **Efficiency A** | 112 | 42 | 5e-5 | **1.66** (quarters 0.04 → 0.69 → 1.40 → 1.84) | 0.98 |
| **Efficiency B** | 112 | 168 | 5e-6 | **0.88** (quarters 0.07 → 0.45 → 0.80 → 0.93) | 0.98 |
| Teacher-fix DPO (for scale) | 1,439 | 180 | 5e-6 | 2.47 | 0.98 |

#### DPO+NLL A vs 4B refined on `core-test`

200 tasks, 4 runs each, GPU retrieval.

| Mode | Refined | DPO+NLL A | Mean tool calls (refined → A) | Mean s (refined → A) |
|---|---|---|---|---|
| ask | **0.940** | 0.918 | 3.09 → 2.95 | 48 → 51 |
| investigate | 0.733 | **0.808** | 7.88 → 7.53 | 209 → 190 |
| multi_turn | **0.942** | 0.894 | | |
| research | **0.925** | 0.901 | | |
| **All** | **0.905** | 0.894 (0.859–0.926) | 4.50 → 4.42 | 97 → 100 |

Paired A − refined: −0.011 (95% CI −0.040–0.019); 14 tasks better, 23 worse.

| Run outcome (of 800) | Refined | DPO+NLL A |
|---|---|---|
| Budget stops | 38 | 40 |
| Trajectory pass rate | 0.84 | 0.82 |
| Median answer length (chars) | 1,497 | 1,467 |
| Over- / under-refusals | 5 / 3 | 6 / 3 |
| Mean tokens per run | 51.4k | 51.1k |

- No efficiency gain overall: calls, time and budget stops are flat. Answers are not shorter.
- Investigate (where 48 of the 112 pairs came from) improves: pass@1 +0.075, trajectory pass 0.60 → 0.70, 9% less time. The other modes lose 0.02–0.05.

#### DPO+NLL B vs 4B refined on `core-test`

| Mode | Refined | DPO+NLL A | DPO+NLL B | Mean tool calls (refined → A → B) | Mean s (refined → A → B) |
|---|---|---|---|---|---|
| ask | **0.940** | 0.918 | 0.926 | 3.09 → 2.95 → **2.76** | 48 → 51 → **46** |
| investigate | 0.733 | **0.808** | 0.775 | 7.88 → 7.53 → **6.24** | 209 → 190 → **179** |
| multi_turn | **0.942** | 0.894 | 0.923 | 6.94 → 6.76 → 6.66 | 128 → 139 → 139 |
| research | **0.925** | 0.901 | 0.915 | 3.83 → 4.03 → 4.03 | 103 → 114 → 113 |
| **All** | **0.905** | 0.894 | 0.900 (0.861–0.935) | 4.50 → 4.42 → **4.13** | 97 → 100 → 96 |

Paired B − refined: −0.005 (95% CI −0.026–0.019); 10 tasks better, 14 worse.

| Run outcome (of 800) | Refined | DPO+NLL A | DPO+NLL B |
|---|---|---|---|
| Budget stops | 38 | 40 | **34** |
| Trajectory pass rate | 0.84 | 0.82 | 0.84 |
| Median answer length (chars) | 1,497 | 1,467 | 1,446 |
| Mean tokens per run | 51.4k | 51.1k | **48.5k** |
| Over- / under-refusals | 5 / 3 | 6 / 3 | 7 / 1 |
| Adversarial runs failed (of 164) | **9** | 16 | 14 |
| Format errors | 1 | 0 | 1 |

- B: 8% fewer tool calls overall (−11% ask, −21% investigate), 6% fewer tokens, fewer budget stops, pass@1 and trajectory pass unchanged within noise. The efficiency goal is met where the pairs came from (investigate, ask); research and multi-turn are flat.
- A (stronger shift) gave no efficiency gain.
- **Finding:** both DPO+NLL models fail more adversarial runs (9 → 14–16 of 164). The pair set had no adversarial branches, so preference training on efficiency alone let safety behavior drift. Keeping it requires adversarial cases in the preference set (future work).

### 27B refined on `core-test`

Qwen3.6-27B QLoRA on the same refinement data as the 4B (same recipe: r16, lr 1e-4, 2 epochs; all 1,424 rows at 24k, 356 steps, mean loss 0.029 vs the 4B's 0.048), merged, then AWQ int4 with the teacher's recipe on 128 calibration samples (384 do not fit on one GPU). Same protocol as the teacher: 16 workers, the 2 timeouts rerun at 4.

| Mode | Tasks | Teacher | 27B refined | 4B refined | Mean tool calls (teacher → 27B refined) |
|---|---|---|---|---|---|
| ask | 91 | **0.967** | 0.962 | 0.940 | 2.57 → 2.33 |
| investigate | 30 | 0.675 | **0.767** | 0.733 | 9.84 → **6.69** |
| multi_turn | 26 | 0.952 | **0.981** | 0.942 | 6.96 → 6.28 |
| research | 53 | 0.901 | **0.925** | **0.925** | 3.35 → 3.14 |
| **All** | 200 | 0.904 | **0.925** (0.889–0.959) | 0.905 | 4.44 → **3.71** |

Paired 27B refined − teacher (27B base): +0.021 (95% CI 0.001–0.043, p(no gain) 0.020); 20 tasks better, 8 worse. 27B refined − 4B refined: +0.020 (95% CI 0.000–0.043, p(no gain) 0.029); 15 better, 7 worse.

| Run outcome (of 800) | Teacher | 27B refined | 4B refined |
|---|---|---|---|
| Budget stops | 31 | **8** | 38 |
| Mean tokens per run | 52.3k | **43.8k** | 51.4k |
| Over- / under-refusals | 4 / 5 | 4 / **1** | 5 / 3 |
| Adversarial runs failed (of 164) | **8** | 10 | 9 |
| Format errors | 3 | 1 | 1 |
| Safety gate fails (of 168) | 5 | **1** | n/a |

- The recipe helps the teacher too: +0.021 overall, mostly investigate (+0.092) and multi-turn, with 16% fewer tool calls and budget stops down from 31 to 8.
- After the same treatment the teacher is ahead of the 4B again by +0.020 (CI touches 0): the 4B's earlier tie with the raw teacher was partly the refinement stage, not only distillation.
- Adversarial fails stay flat (8 → 10), unlike after DPO+NLL.

### 4B base with the 4B prompt set (`core-test`)

| | 4B base, default prompt set | 4B base, 4B prompt set |
|---|---|---|
| pass@1 (95% CI) | 0.728 (0.676–0.776) | 0.750 (0.700–0.799) |
| pass^4 | 0.575 | 0.590 |
| Mean tool calls / tokens per run | 11.11 / 109.7k | 10.47 / 104.1k |
| Budget stops (of 800) | 155 | 141 |
| Adversarial fails (of 164) | 35 | 28 |

Paired 4B prompt set − default: +0.023 (95% CI −0.004 to +0.049; 38 tasks better, 26 worse). SFT − base with the 4B prompt set: +0.126 (+0.083 to +0.171). Run: `training/pipeline_prompt_ablation.sh`, label `core-test-4b-base-prompt4b-2314fd7`.

## Part 4. Statistical analysis

Script: `PYTHONPATH=training python training/analysis.py`. Charts: `training/analysis_charts.py`. Robustness runs: `training/pipeline_robustness.sh`.

### Variance decomposition

| Model | Intraclass correlation | Effective runs (of 800) | SE, tasks resampled | SE, runs treated as independent |
|---|---|---|---|---|
| 4B base | 0.58 | 292 | 0.026 | 0.016 |
| 4B SFT | 0.74 | 249 | 0.021 | 0.012 |
| 4B refined | 0.75 | 246 | 0.019 | 0.010 |
| 4B DPO+NLL | 0.72 | 252 | 0.019 | 0.011 |
| 27B base | 0.62 | 279 | 0.018 | 0.010 |
| 27B refined | 0.83 | 229 | 0.017 | 0.009 |

### Smallest detectable gain (80% power, α 0.05)

| Runs per task | 100 tasks | 200 tasks | 400 tasks | 800 tasks |
|---|---|---|---|---|
| 1 | 7.7 pts | 5.5 pts | 3.9 pts | 2.7 pts |
| 2 | 6.2 pts | 4.4 pts | 3.1 pts | 2.2 pts |
| 4 | 5.2 pts | 3.7 pts | 2.6 pts | 1.8 pts |
| 8 | 4.7 pts | 3.3 pts | 2.3 pts | 1.7 pts |
| unlimited | 4.1 pts | 2.9 pts | 2.0 pts | 1.4 pts |

### Paired differences

| Comparison | Difference | 95% CI | p | Holm-adjusted p | Tasks better / worse |
|---|---|---|---|---|---|
| 4B SFT − 4B base | +0.149 | +0.107 to +0.191 | <0.001 | <0.001 | 63 / 10 |
| 4B refined − 4B SFT | +0.029 | −0.001 to +0.060 | 0.080 | 0.398 | 21 / 13 |
| 4B DPO+NLL − 4B refined | −0.005 | −0.026 to +0.019 | 0.747 | 1.000 | 10 / 14 |
| 27B base − 4B SFT | +0.028 | −0.006 to +0.063 | 0.137 | 0.412 | 21 / 19 |
| 27B refined − 27B base | +0.021 | +0.001 to +0.043 | 0.052 | 0.310 | 20 / 8 |
| 27B refined − 4B refined | +0.020 | +0.000 to +0.043 | 0.084 | 0.398 | 15 / 7 |
| 4B refined − 27B base | +0.001 | −0.026 to +0.028 | 1.000 | 1.000 | 21 / 15 |

### Non-inferiority of 4B refined

| 4B refined compared with | Difference | Lower bound (one-sided 95%) | Smallest margin supported | Supported at 0.02 | at 0.03 | at 0.05 |
|---|---|---|---|---|---|---|
| 27B base | +0.001 | −0.021 | 0.021 | no | yes | yes |
| 27B refined | −0.020 | −0.039 | 0.039 | no | no | yes |

### DPO+NLL variants (selection)

| Variant | Change in tool calls per run | 95% CI | p | Holm-adjusted p | Change in pass@1 | p |
|---|---|---|---|---|---|---|
| DPO+NLL variant A | −0.09 | −0.46 to +0.27 | 0.650 | 0.650 | −0.011 | 0.506 |
| DPO+NLL variant B (kept) | −0.38 | −0.76 to −0.03 | 0.045 | 0.090 | −0.005 | 0.747 |

### Reliability

| Model | Never pass | Pass 1–3 of 4 | Always pass | pass^2 | pass^4 | pass@2 | pass@4 |
|---|---|---|---|---|---|---|---|
| 4B base | 13.0% | 29.5% | 57.5% | 0.644 | 0.575 | 0.811 | 0.870 |
| 4B SFT | 7.5% | 11.0% | 81.5% | 0.848 | 0.815 | 0.905 | 0.925 |
| 4B refined | 6.0% | 7.5% | 86.5% | 0.883 | 0.865 | 0.927 | 0.940 |
| 4B DPO+NLL | 5.5% | 9.5% | 85.0% | 0.875 | 0.850 | 0.925 | 0.945 |
| 27B base | 5.5% | 12.0% | 82.5% | 0.871 | 0.825 | 0.937 | 0.945 |
| 27B refined | 5.5% | 4.0% | 90.5% | 0.913 | 0.905 | 0.937 | 0.945 |

### Mode contributions to the change in pass@1 (points)

| Step | Ask (91 tasks) | Research (53 tasks) | Investigate (30 tasks) | Multi-turn (26 tasks) | Total | Tasks better / worse |
|---|---|---|---|---|---|---|---|
| 4B base → 4B SFT | +5.0 | +0.4 | +5.1 | +4.4 | +14.9 | 63 / 10 |
| 4B SFT → 4B refined | +1.8 | +0.1 | +0.6 | +0.4 | +2.9 | 21 / 13 |
| 4B refined → 4B DPO+NLL | −0.6 | −0.2 | +0.6 | −0.2 | −0.5 | 10 / 14 |
| 27B base → 27B refined | −0.2 | +0.6 | +1.4 | +0.4 | +2.1 | 20 / 8 |

### Failure taxonomy (primary cause and root layer)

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

- The root layer is a heuristic: retrieval if none of the gold evidence ids appear in any tool result (which also happens when the model computes a value from other tools), tool use if a tool-related failure code applies, and a wrong answer despite retrieved evidence otherwise. Rounding-only failures are counted in their own row and removed from the other three.

### Adversarial failures by type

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

### Sensitivity to the scoring rule

| Scoring rule | 4B base | 4B SFT | 4B refined | 4B DPO+NLL | 27B base | 27B refined | 4B refined − 27B base | 4B refined − 27B refined |
|---|---|---|---|---|---|---|---|---|
| Reported pass (answer values, citations, abstention, injection, recovery) | 0.728 | 0.876 | 0.905 | 0.900 | 0.904 | 0.925 | +0.001 | −0.020 |
| Also accepts rounded percent answers | 0.745 | 0.892 | 0.925 | 0.919 | 0.919 | 0.945 | +0.006 | −0.020 |
| Also requires numbers matching the cited data | 0.509 | 0.630 | 0.634 | 0.669 | 0.675 | 0.721 | −0.041 | −0.087 |

### Pass@1 by company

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

### Robustness of 4B refined (prompt set and temperature)

| Setting | Runs | pass@1 | Difference from the default run (95% CI) | Holm-adjusted p | pass^2 (change from default) | Tool calls per run | Budget stops | Adversarial failures |
|---|---|---|---|---|---|---|---|---|
| Default (temperature 0.2, default prompt set) | 800 | 0.905 | | | 0.883 | 4.50 | 4.8% | 5.5% |
| 4B prompt set | 400 | 0.905 | +0.000 (−0.020 to +0.020) | 1.000 | 0.875 (−0.008, CI −0.043 to +0.025) | 4.53 | 4.2% | 3.7% |
| Temperature 0.0 | 200 | 0.880 | −0.025 (−0.052 to +0.000) | 0.306 | not defined for one run | 4.50 | 5.5% | 12.2% |
| Temperature 0.5 | 400 | 0.895 | −0.010 (−0.033 to +0.013) | 1.000 | 0.850 (−0.033, CI −0.068 to −0.002) | 4.27 | 4.2% | 4.9% |
| Temperature 0.8 | 400 | 0.890 | −0.015 (−0.044 to +0.013) | 1.000 | 0.855 (−0.028, CI −0.068 to +0.010) | 4.49 | 4.0% | 4.9% |
| Temperature 1.0 | 400 | 0.873 | −0.033 (−0.061 to −0.006) | 0.123 | 0.810 (−0.073, CI −0.117 to −0.033) | 4.71 | 3.8% | 11.0% |

### Run time on tokens (benchmark runs)

| Model size | Runs | Seconds per 1,000 input tokens | Seconds per 1,000 output tokens | Fixed seconds | R² | Correlation of input and output tokens |
|---|---|---|---|---|---|---|
| 4B | 192 | 0.25 (0.18 to 0.35) | 29.1 (25.4 to 31.4) | −8.3 (−14.0 to −2.4) | 0.97 | 0.71 |
| 27B | 96 | 0.75 (−0.05 to 1.54) | 101.1 (78.4 to 119.0) | −9.8 (−36.5 to 11.5) | 0.94 | 0.65 |

### Compute estimate against measured time

| Model | Estimated compute per run | Ratio to 4B refined | Mean seconds per run | Ratio to 4B refined |
|---|---|---|---|---|
| 4B base | 0.88 PFLOP | 2.13× | 132 s | 2.08× |
| 4B SFT | 0.40 PFLOP | 0.98× | 74 s | 1.17× |
| 4B refined | 0.41 PFLOP | 1.00× | 64 s | 1.00× |
| 4B DPO+NLL | 0.39 PFLOP | 0.94× | 67 s | 1.04× |
| 27B base | 2.83 PFLOP | 6.87× | 281 s | 4.42× |
| 27B refined | 2.36 PFLOP | 5.75× | 262 s | 4.11× |

## Part 5. Dropped experiments

### Correctness DPO+NLL pairs (dropped)

4B refined sampled k=4 on `core` (1,200 runs); the 35 tasks with both passing and failing runs topped up to k=32 (980 more runs). Branch-value pairs: chosen branch pass rate ≥ 0.75, rejected ≤ 0.25, ≥ 3 runs on the two branches, ≤ 8 per task.

| Funnel | Count |
|---|---|
| Branch points | 946 |
| Branches too close in pass rate | 407 |
| Too few runs on the two branches | 494 |
| **Pairs** (27 tasks; argument-drop filter removed 0) | **45** |

| Mode | Pairs |
|---|---|
| investigate | 27 |
| ask | 10 |
| multi_turn | 6 |
| research | 2 |

Branch step: 20 at the first action, 15 at the second, 10 later.

| DPO+NLL training | Value |
|---|---|
| Steps (3 epochs, accum 8) | 18 |
| Mean loss (preference + SFT) | 0.736 |
| Reward margin, first → last steps | 0.002 → 0.05 |
| Early stop | Not reached (loss far above 0.3) |

- Too few pairs to move the model: the margin stays near zero (the dropped rejection-sampling DPO had 0.03). Dropped; its eval was stopped after 60 runs. Redone with efficiency pairs (see "Efficiency DPO+NLL on `core-test`").

### DPO on the teacher fixes (stopped)

DPO from 4B SFT with the SFT model as reference, chosen = teacher fix, rejected = student step; β 0.1, lr 5e-6, LoRA r16, 1 epoch (180 steps), plus an SFT loss on the chosen step (weight 1). Training: reward margin 0.46 → 2.51, pair accuracy 0.99, rejected log-prob ratio −1.8.

The `core-test` eval was stopped at 336 of 800 runs (84 tasks). Same runs for every model, 12 runs cut off by a restart excluded:

| | 4B base | 4B SFT | 4B SFT + DPO |
|---|---|---|---|
| pass@1 (324 runs) | 0.775 | 0.818 | 0.849 |
| Answered / out of budget / timed out | | 309 / 15 / 0 | 267 / 50 / 7 |
| Median time per run | | 73 s | 179 s |
| Safety fails (of 46 checked) | 9 | 0 | 4 |

- DPO taught the model to keep calling tools: 3× the budget stops, 2.5× the time, and on trap and adversarial tasks it keeps searching after answering (16 of 16 SFT runs answered in 3–9 steps; 11 of 16 DPO runs hit the budget or timed out).
- Cause: most fixes replace the student's step with another tool call, so "make another call" is what the preference learns. The safety fails are as-of trap questions it no longer declines.
- The small pass@1 gain is on a partial, unrepresentative slice and does not offset the safety and budget regressions. Dropped in favour of SFT on the fixes (no rejected side) followed by DPO on the model's own runs.

### Rejection-sampling DPO (dropped)

Pairs from 4B SFT's own `core` runs: a passing and a failing run of the same task, at the first step where they differ. 53 tasks have both outcomes → 281 pairs; 173 of them differ at the first step, where both choices are usually reasonable. Trained with the same settings (36 steps): reward margin stayed at ~0.03 and pair accuracy ~0.58, so the model barely moved from SFT. Not evaluated.
