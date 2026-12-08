# Results

> **Answers:** What did we find? Every number, from the teacher baseline onward.

Methods are in [`evaluation.md`](evaluation.md). Run outputs are local under `results/` and never committed.

Only runs on the frozen, Claude-verified ERA-Bench 1.1.0 are logged here. Earlier runs (ERA-Bench 0.x, temperature 0) were removed.

## 1. Teacher tuning on the quick sets

All runs: ERA-Bench 1.1.0, re-scored with `eval-v1.8`/`eval-v1.9` rules, teacher Qwen3.6-27B INT4 (`cyankiwi/Qwen3.6-27B-AWQ-INT4`, TP=2), temperature 0.2, thinking off, k=1, 4 workers. Agent commits are on the `iterate/*` branches of `equity-research-agent`. Quick set = `tasks/quick.tsv` (33 tasks, tuned on); quick set 2 = `tasks/quick2.tsv` (32 tasks, disjoint, held out).

| Run | Agent | Change | Set | pass@1 | 95% CI | Median s/task | Tool calls/task | Tool errors |
|---|---|---|---|---|---|---|---|---|
| `q7-894ed42` | `894ed42` | original agent | quick | 0.697 | 0.53–0.83 | 82 | 4.9 | 44 |
| `q7-17b0fcc` | `17b0fcc` | prompt rules, alias table | quick | 0.758 | 0.59–0.87 | 81 | 3.7 | 30 |
| `q7-241cd51` | `241cd51` | + `financials` stops deriving Q4, SQLite busy timeout, `thinking` from config | quick | 0.788 | 0.62–0.89 | 78 | 4.4 | 49 |
| `q7-e0e8ed5` | `e0e8ed5` | + review turn, rules for follow-ups, ranges, partial answers | quick | 0.939 | 0.80–0.98 | 91 | 4.2 | 38 |
| `q7-08e36d3` | `08e36d3` | + investigate re-plan removed | quick | **0.970** | 0.85–0.99 | 89 | 3.9 | 30 |
| `q7-69b672c` | `69b672c` | + typed answer tool, strict schemas, structured errors (period regex shown to the model) | quick | 0.939 | 0.80–0.98 | 132 | 4.8 | 48 |
| `q7-ff05b3d` | `ff05b3d` | + period patterns hidden from the model | quick | **0.970** | 0.85–0.99 | 98 | 3.3 | 13 |
| `q2-ff05b3d` | `ff05b3d` | held-out check | quick2 | **0.969** | 0.84–0.99 | 102 | 4.0 | 18 |

**Findings:**

- **+0.27 on the quick set** (0.697 → 0.970), held on the held-out set (0.969): the fixes generalise rather than fit the 33 tasks.
- **Biggest single gain: the review turn** (+0.15). The agent's claim check now runs before the answer is final and sends the model one revision turn listing unverified claims and uncited numbers. It fixed citation failures (BKNG, TRIP variance; EXPE false premise), with the period-range and follow-up rules fixing trend and multi-turn failures.
- **Typed interface: same score, 60% fewer tool errors** (30 → 13), no invented `answer` tool calls. Showing the period regex in the schema made the model write `"FY2026E, 2026Q2"` (28 of 31 argument errors in `69b672c`); keeping patterns server-side fixed it.
- **Re-plan removal:** no loss; follow-ups appeared in 5–10% of investigate runs and passed less often.
- **Remaining teacher failures:** `inv-cart-dash-grocery` (passes about 1 run in 3), false-premise answers quoting the filing's rounded growth instead of a calculator result (`gen-adv-false-premise-expe-2026q1`).
- **Caveat:** 65 tasks at k=1; CIs are about ±0.08. Single-task flips between runs are noise.

**Scoring changes during tuning** (re-scored; only fail → pass): unit-handling tasks require the asked unit (`eval-v1.6`); whole-number percent golds match answers that round to them, e.g. 21.62% for 22% (`eval-v1.8`).

## 2. 4B student vs teacher on the quick sets

Arm A: `Qwen/Qwen3.5-4B` (bf16, one GPU) on the teacher's exact harness and prompts (agent `ff05b3d`, `prompts/27b`), temperature 0.2, thinking off, k=1.

| Set | Teacher | 4B | Gap |
|---|---|---|---|
| Quick set | 32/33 = 0.970 | 28/33 = 0.848 (CI 0.69–0.93) | −0.12 |
| Quick set 2 | 31/32 = 0.969 | 23/32 = 0.719 (CI 0.55–0.84) | −0.25 |
| **Both** | **63/65 = 0.969** | **51/65 = 0.785** | **−0.18** |

| Mode (both sets) | Tasks | Teacher | 4B |
|---|---|---|---|
| Ask | 32 | 31 | 24 |
| Research | 20 | 20 | 19 |
| Multi-turn | 9 | 9 | 6 |
| Investigate | 4 | 3 | 2 |

| Behaviour (per set: quick / quick2) | Teacher | 4B |
|---|---|---|
| Median s/task | 98 / 102 | 58 / 67 |
| Tool calls/task | 3.3 / 4.0 | 7.2 / 7.8 |
| Tool errors | 13 / 18 | 90 / 91 |
| of which repeated identical calls | 0 / 3 | 71 / 81 |

**4B failures (14):** forecast questions in Ask answered instead of declined (4), Ask → Research follow-ups forecasting the wrong metric (2), investigate (2), and one each of uncited period range, unhandled injected tool timeout, unit trap, false premise, coreference, variance-review ref.

**Findings:**

- **Gap 0.18, above the ~0.10 distillation threshold**; concentrated in Ask mode (−7 tasks). Research is nearly even (19/20).
- **The 4B loops:** about 80% of its tool errors are repeats of a call it already made; it uses twice the teacher's tool calls and is still faster per task.
- **Forecast-in-Ask is the largest single failure**, the same behaviour the FP8 baseline failed on before the prompt rules.

## 3. No-model control

Agent `ff05b3d` with the LLM replaced by a keyword script (`agent_under_test: no-model`).

| Set | Passes | Tasks |
|---|---|---|
| Quick set | 6/33 = 0.182 | 3 abstention (as-of trap, 2 forecast-in-Ask: the stub abstains when no data comes back), 3 lookups/comparisons (dumping every returned number includes the gold) |
| Quick set 2 | 9/32 = 0.281 | 4 abstention (as-of trap, 3 forecast-in-Ask), 2 valuation price-target lookups, 1 comparison, 1 KPI lookup, 1 prompt injection (override value) |

These are not new harness leaks: the control run used to build the quick set covered only the old 39-task set, so these tasks were never screened. Excluding them: quick set teacher 26/27 = 0.963, 4B 24/27 = 0.889; quick set 2 teacher 22/23 = 0.957, 4B 16/23 = 0.696; both sets teacher 48/50 = 0.960, 4B 40/50 = 0.800 (gap 0.16). The abstention check is the weakest: a stub that abstains whenever no data comes back passes 7 of the 9 abstention tasks across both sets, while the 4B fails 4 of them by forecasting.

## 4. SFT feasibility: train on the quick set (2026-12-07)

Sanity check that the 4B can learn the teacher's behaviour. Throwaway adapter: trained on dev tasks, never used for the real comparison.

**Data.** Teacher (`2314fd7`, `prompts/27b`) on the quick set at k=4 with the call log on (`sft-quick-teacher-k4`): 123/132 runs pass (0.932). Rejection sampling keeps runs whose rule `pass` is true, giving 163 conversations (ask 60, research 39, multi-turn 48, investigate 16); 10 longer than 16k tokens dropped at training. Accepted runs still include 32 with a tool error, 7 forced answers and 4 missing a required tool, because `pass` checks answers only.

**Training.** `training/sft.py`: LoRA r=16, alpha 32, attention, linear-attention and MLP projections; lr 1e-4 cosine, 2 epochs, batch 1 × accum 8 (40 steps), max 16k tokens, loss on assistant tokens only; bf16 base on one RTX 4080 SUPER (13.2 GB), 16 min. Train loss 0.081 → ~0.04.

| Set | Agent | pass@1 | Model-dependent | Calls/task | Repeated calls | Tool errors |
|---|---|---|---|---|---|---|
| Quick (trained on) | Teacher 27B | 0.970 | 26/27 | 3.3 | 0 | 13 |
| | 4B untrained | 0.848 | 24/27 | 7.2 | 71 | 90 |
| | 4B + LoRA | 0.909 | | 3.6 | 15 | 31 |
| Quick 2 (held out) | Teacher 27B | 0.969 | 22/23 | 4.0 | 4 | 17 |
| | 4B untrained | 0.719 | 16/23 | 7.8 | 82 | 90 |
| | 4B + LoRA | **0.875** | **20/23** | 4.9 | 32 | 46 |

On held-out quick set 2 the adapter gains 7 tasks and loses 2 (`gen-adv-forecast-in-ask-trip-2026q2`, `gen-adv-false-premise-expe-2026q1`): it closes about two thirds of the gap to the teacher after 16 minutes of training on 33 dev tasks. Feasibility confirmed; the real student trains on the train split only.

### 4b. DPO feasibility on top of the SFT adapter (2026-12-07/08)

**Data.** SFT student on the quick set at k=4 with the call log on (`dpo-quick-student-k4`, pass@1 0.902). Each bad student step is paired with a teacher fix that was checked by running it: 113 pairs (repeated call 56, bad answer 22, not found 18, calculation error 17), none dropped for length.

**Training.** `training/dpo.py` on the merged SFT model: LoRA r=16, lr 5e-6, β 0.1, SFT weight 1.0, 2 epochs, accum 8 (30 steps), 22 min. Reward accuracy reached 0.875–1.0, but margins stayed small (~0.13).

Quick set 2 (held out), k=4, 128 runs each:

| Agent | pass@1 (95% CI) | pass^4 | Safety gate fails | Runs with repeats | Runs with tool errors | Error steps | Calls/run | Hit budget | Over / under-refusal |
|---|---|---|---|---|---|---|---|---|---|
| 4B + SFT | 0.812 (0.69–0.92) | 0.750 | 4/32 | 23 | 37 | 293 | 6.04 | 8 | 3.1% / 25% |
| 4B + SFT + DPO | **0.875** (0.77–0.96) | 0.781 | 2/32 | 20 | 40 | 246 | 5.56 | 7 | 1.0% / 12.5% |

The bar is met (pass@1 beats SFT), but it rests on one seed and a few tasks. It gains 11 passes on 4 tasks (`gen-mt-volume-model-dash` 1→4, `err-kpis-timeout-dash-adj-ebitda` 1→3, `gen-adv-false-premise-expe` 1→3, `gen-adv-forecast-in-ask-trip` 0→2) and loses 1 (`gen-inv-growth-scenario-cart` 1→0). The quick-set k=1 score (0.909) is in-sample, so it is not evidence.

**Tool errors.** Error steps fell by 16% (repeated calls on `company_kpis`, `financials` and `run_scenario` mostly gone), but more runs have at least one error (37 → 40). DPO moved calculator use from `op` to free `expression` (2 → 47 calls). That brought a new error, `"FY - 9M"`, where an identifier starts with a digit. The student then repeats the same call until the budget runs out (`gen-q4-cart-revenue`: 2 of 4 runs hit the budget, though they still pass). One `gen-inv-growth-scenario-cart` run kept calling the calculator after `budget_exhausted` 48 times. The wrong-input-name errors (`a/b` vs `old/new`, `numerator/denominator` vs `part/total`) are unchanged: 25 vs 26. Recovering after a calculator error is the weak spot. The pairs teach the next step, not how to read the error message.

**Template check.** The student template writes non-string tool arguments with Python `str()`, so the answer tool's `abstained` becomes `False`/`True`, and `table` and `scope_notice` become `None`. This happens in 144 of 163 rendered SFT conversations and in 8 chosen and 22 rejected DPO completions (both sides in the same style; no lowercase forms). vLLM's `qwen3_coder` parser lowercases booleans and reads `None` with `ast.literal_eval`. No student run produced a `"None"` string or a format error. So it is harmless at serve time and does not block training. Normalising would only matter for matching the teacher's text exactly.

## 5. Judge calibration

TODO: κ and % agreement per dimension on the 50 human-verified runs.

## 6. Training data

TODO: rejection rates and accepted distribution (SFT); pair counts by bucket (DPO).

## 7. Checkpoints

| Model | pass@1 (mean ± std, 3 seeds) | pass^4 | Safety gate | Median s/run | Tokens/run |
|---|---|---|---|---|---|
| Small base | | | | | |
| + SFT | | | | | |
| + SFT + DPO | | | | | |
| Teacher (Qwen3.6-27B) | | | | | |

## 8. Distribution shift

TODO: tool-call distribution, calls per run, step cost, failure buckets, abstention balance, held-out companies, fixed / broken tasks.
