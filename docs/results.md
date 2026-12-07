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

## 4. Judge calibration

TODO: κ and % agreement per dimension on the 50 human-verified runs.

## 5. Training data

TODO: rejection rates and accepted distribution (SFT); pair counts by bucket (DPO).

## 6. Checkpoints

| Model | pass@1 (mean ± std, 3 seeds) | pass^4 | Safety gate | Median s/run | Tokens/run |
|---|---|---|---|---|---|
| Small base | | | | | |
| + SFT | | | | | |
| + SFT + DPO | | | | | |
| Teacher (Qwen3.6-27B) | | | | | |

## 7. Distribution shift

TODO: tool-call distribution, calls per run, step cost, failure buckets, abstention balance, held-out companies, fixed / broken tasks.
