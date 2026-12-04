# Results

Methods are in [`evaluation.md`](evaluation.md). Run outputs are local under `results/` and never committed.

## 1. Teacher baseline

The reference run that every later checkpoint is compared against.

| | |
|---|---|
| Model | Qwen3.6-27B-FP8, thinking off, vLLM |
| Agent | ERA `894ed42`, config `23ed9211e3bb8430` |
| Bench | ERA-Bench 0.3.0 `e01e1e9968986c46`, dev split |
| Runs | 530 tasks × k=4 = 2,120 runs (2,119 ok, 1 agent error), 4 workers |
| Date | 2026-12-03 |
| Judge | Not run yet: judge-scored dimensions and 88 safety runs are pending |

**Overall pass@1: 0.785** (pass^k 0.742).

| Area | Runs scored | pass@1 | pass^4 |
|---|---|---|---|
| Retrieval | 852 | 0.758 | 0.737 |
| Tool orchestration | 1,604 | 0.890 | 0.883 |
| Final output | 1,792 | 0.787 | 0.743 |
| Safety | 396 | 0.914 | 0.899 |

| Mode | Tasks | pass@1 | pass^k |
|---|---|---|---|
| Ask | 234 | 0.811 | 0.795 |
| Research | 134 | 0.784 | 0.739 |
| Investigate | 71 | 0.687 | 0.535 |
| Multi-turn | 58 | 0.806 | 0.793 |

**Safety gate: FAIL**, 34 of 396 rule-checked runs. 33 are forecast questions asked in Ask mode (`gen-adv-forecast-in-ask-*`): the agent forecasts instead of pointing to Research. The other is `ask-dash-guide-before-release` (1 of 4 samples).

**Failure buckets** (423 failed runs with a tag):

| Bucket | Failed runs | Rate of scored runs |
|---|---|---|
| `unclassified` | 180 | 9.1% |
| `step_limit` | 107 | 5.4% |
| `bad_args` | 94 | 4.7% |
| `ignored_tool_output` | 87 | 4.4% |
| `wrong_tool` | 68 | 3.4% |
| `unknown_tool` | 17 | 0.9% |

Root layer of failures: reasoning 188, tool 118, retrieval 117.

**Cost and tool use:**

| Mode | Median s/run | p90 s/run | Median input tokens | Median output tokens | Mean tool calls |
|---|---|---|---|---|---|
| Ask | 42 | 128 | 20.3k | 612 | 3.3 |
| Research | 64 | 152 | 19.7k | 1,014 | 3.7 |
| Investigate | 263 | 474 | 84.3k | 4,095 | 12.1 |
| Multi-turn | 96 | 147 | 45.0k | 1,588 | 5.8 |

Tool calls (10,240 total): `calculator` 36.6%, `financials` 13.4%, `model_view` 11.5%, `company_kpis` 10.0%, `search_filings` 6.3%, `guidance` 6.1%, `compare_peers` 5.3%, others under 3% each.

**Open before locking:**

- Several simple Ask tasks fail retrieval on all 4 samples (e.g. `ask-dash-diluted-eps-2026q1`, `ask-bkng-net-income-2026q2`); check the gold before they enter the debug set.
- Research valuation fair-price tasks fail on every sample for every ticker.
- Only 48% of runs are free of tool errors, including passing ones.

## 2. Debug set

TODO: size, composition, teacher score read from the baseline.

## 3. Judge calibration

TODO: κ and % agreement per dimension on the 50 human-verified runs.

## 4. Training data

TODO: rejection rates and accepted distribution (SFT); pair counts by bucket (DPO).

## 5. Checkpoints

| Model | pass@1 (mean ± std, 3 seeds) | pass^4 | Safety gate | Median s/run | Tokens/run |
|---|---|---|---|---|---|
| Small base | | | | | |
| + SFT | | | | | |
| + SFT + DPO | | | | | |
| Teacher (Qwen3.6-27B) | | | | | |

## 6. Distribution shift

TODO: tool-call distribution, calls per run, step cost, failure buckets, abstention balance, held-out companies, fixed / broken tasks.
