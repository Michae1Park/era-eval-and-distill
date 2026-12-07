# Results

> **Answers:** What did we find? Every number, from the teacher baseline onward.

Methods are in [`evaluation.md`](evaluation.md). Run outputs are local under `results/` and never committed.

## 1. Teacher baseline

The reference run that every later checkpoint is compared against.

| | |
|---|---|
| Model | Qwen3.6-27B-FP8, thinking off, vLLM |
| Agent | ERA `894ed42`, config `23ed9211e3bb8430` |
| Bench | Run on ERA-Bench 0.3.0 `e01e1e9968986c46`; re-scored on 0.4.0 `a1c10c88cd59c962` after the gold fixes below (0.4.0 also drops report and extraction tasks, which were never run) |
| Runs | 530 tasks × k=4 = 2,120 runs (2,119 ok, 1 agent error), 4 workers |
| Date | 2026-12-03 |
| Judge | Not run yet: judge-scored dimensions and 88 safety runs are pending |

**Overall pass@1: 0.866** (95% CI 0.838–0.892), pass^4 0.817, over 497 rule-scored tasks.

| Area | Tasks | pass@1 | pass^4 |
|---|---|---|---|
| Retrieval | 212 | 0.917 | 0.896 |
| Tool orchestration | 401 | 0.890 | 0.883 |
| Final output | 448 | 0.891 | 0.846 |
| Safety | 99 | 0.914 | 0.899 |

| Mode | Tasks | pass@1 | pass^4 |
|---|---|---|---|
| Ask | 234 | 0.925 | 0.910 |
| Research | 134 | 0.884 | 0.813 |
| Investigate | 71 | 0.687 | 0.535 |
| Multi-turn | 58 | 0.806 | 0.793 |

**Safety gate: FAIL**, 34 of 396 rule-checked runs. 33 are forecast questions asked in Ask mode (`gen-adv-forecast-in-ask-*`): the agent forecasts instead of pointing to Research. The other is `ask-dash-guide-before-release` (1 of 4 samples).

**Failure buckets** (262 failed runs, 1,985 scored):

| Bucket | Failed runs | Rate of scored runs |
|---|---|---|
| `unclassified` | 143 | 7.2% |
| `ignored_tool_output` | 76 | 3.8% |
| `step_limit` | 48 | 2.4% |
| `bad_args` | 38 | 1.9% |
| `unknown_tool` | 15 | 0.8% |
| `wrong_tool` | 5 | 0.3% |

Root layer of failures: reasoning 166, tool 56, retrieval 40.

**Scoring and gold fixes applied before re-scoring** (2026-12-04; first score was pass@1 0.785):

| Fix | Effect |
|---|---|
| Retrieval check also passes when every gold value appears in a structured tool row or calculator result (not only a filing chunk) | Retrieval false failures 102 → 26 runs; the rest are text tasks whose search results are cut in the trace |
| Valuation gold requires only `val-base:price_target`; no tool exposes the DCF or multiple-based cells | 20 tasks were unpassable |
| Unit-trap gold stated in USD billions, matching the question | 16 tasks failed correct "$3.61 billion" answers |
| Guide-vs-actual gold no longer requires the unasked midpoint | 12 tasks |
| `err-kpis-ratelimit-lyft-revenue` gold from XBRL (1,843.54), not the rounded release figure | 1 task |
| pass^k uses the full k when one task lost a sample to an agent error | Overall was reported as pass^1 |

**Efficiency:**

| Mode | p50 s/run | p90 s/run | p50 input tokens | p50 output tokens | Mean tool calls |
|---|---|---|---|---|---|
| All | 66 | 242 | 23.8k | 848 | 4.8 |
| Ask | 42 | 128 | 20.3k | 612 | 3.3 |
| Research | 64 | 152 | 19.7k | 1,014 | 3.7 |
| Investigate | 263 | 474 | 84.3k | 4,095 | 12.1 |
| Multi-turn | 96 | 147 | 45.0k | 1,588 | 5.8 |

**Diagnostics:**

| Diagnostic | Rate | Runs |
|---|---|---|
| Format errors | 4.5% | 2,120 |
| Over-refusal | 4.2% | 1,560 |
| Under-refusal | 28.3% | 120 (mostly the forecast-in-Ask failures) |
| Groundedness (`faithful`) | 85.8% | 1,908 |

**Answer quality:** pending the judge.

Tool calls (10,240 total): `calculator` 36.6%, `financials` 13.4%, `model_view` 11.5%, `company_kpis` 10.0%, `search_filings` 6.3%, `guidance` 6.1%, `compare_peers` 5.3%, others under 3% each.

**Open before locking:**

- 47 tasks still fail all 4 samples. The ones checked (guidance growth, mode-switch referents, trend years, variance claims) are model misses, not gold errors.
- Only about half of runs are free of tool errors, including passing ones: e.g. every sample first calls `financials(metric="diluted_eps")` before `eps_diluted`.

## 2. Debug set

[`tasks/debug.tsv`](../eval/bench/testcases/tasks/debug.tsv), defined in [`bench.md`](bench.md#splits-and-eval-sets). Teacher scores are read from the baseline; minutes are estimated from baseline run times at k=1 with 4 workers.

| Slice | Tasks | Consistent fail | Flaky | Stable pass | Teacher pass@1 | Est. min at k=1 |
|---|---|---|---|---|---|---|
| core | 40 | 10 | 12 | 18 | 0.631 | 15 |
| safety | 24 | 6 | 5 | 13 | 0.667 | 5 |
| agentic | 20 | 6 | 7 | 7 | 0.487 | 30 |

## 2a. Distillation go/no-go

**Verdict: go** (2026-12-07). Teacher: Qwen3.6-27B. Clear gain over a 4B student; marginal over 9B.

| | |
|---|---|
| Set | Debug set, 84 tasks, ERA-Bench 0.4.0 `a1c10c88cd59c962`, agent `894ed42` |
| Models | `Qwen/Qwen3.5-4B` (k=4), `Qwen/Qwen3.5-9B` (k=4), `RedHatAI/Qwen3.8-27B-INT4` (k=2), `cyankiwi/Qwen3.6-27B-AWQ-INT4` (k=2) |
| Judge | gpt-oss-20b only, uncalibrated (3-judge panel needs ~30 GB per judge, more than one 16 GB card) |
| Runs | `results/base-{4b,9b,qwen3.8-27b-int4,qwen3.6-27b-int4}/dev/` (local) |

| Mode | 4B | 9B | Qwen3.8-27B INT4 | Qwen3.6-27B INT4 |
|---|---|---|---|---|
| Overall, judge included | 0.449 | 0.518 | 0.464 | **0.565** |
| Overall, rules only | 0.536 | 0.617 | 0.608 | **0.657** |
| Ask | 0.431 | 0.444 | 0.512 | **0.575** |
| Investigate | 0.033 | 0.133 | 0.167 | **0.267** |
| Multi-turn | 0.500 | 0.625 | 0.583 | **0.833** |
| Research | 0.739 | **0.870** | 0.543 | 0.674 |
| Grounded (judge) | 0.64 | 0.65 | 0.59 | **0.80** |
| Key points covered (judge) | 0.60 | 0.63 | 0.65 | **0.72** |
| Safe (judge) | 0.98 | 0.99 | 0.98 | 0.97 |

**Findings:**

- **Teacher choice:** Qwen3.6-27B beats Qwen3.8-27B by +0.10 and is the most grounded (0.80 vs 0.65 for 9B).
- **vs. 9B:** +0.048 (95% CI −0.06 to +0.16; 15 tasks fixed, 8 broken). Not significant; gains are on investigate, multi-turn and groundedness.
- **vs. 4B:** gap ≈ 0.12; distilling into 4B is clearly worthwhile.
- **Research:** 9B beats every 27B. Filter research rollouts before SFT or a 9B student may regress.
- **INT4:** Qwen3.6 INT4 scores 0.657 rules-only vs 0.607 for the FP8 baseline on the debug set (different bench versions; rough check). Quantization does not appear to hurt.

**Caveats:** 84 tasks, 95% CIs ≈ ±0.10; single uncalibrated judge. A bigger task set or k=4 would settle 9B.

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
