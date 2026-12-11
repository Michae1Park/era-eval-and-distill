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

## 5. Teacher baseline on full dev (2026-12-08)

Teacher Qwen3.6-27B AWQ INT4 (TP=2), agent `2314fd7`; the last top-up ran on `3528edc`, whose Ask behaviour is the same. All 480 rule-scored dev tasks, 4 samples each (1,920 runs). Full dev is the headline because it is unbiased; the core set is chosen by difficulty (§6).

| Mode | Tasks | Runs | pass@1 | 95% CI | Median s | Median tool calls |
|---|---|---|---|---|---|---|
| ask | 222 | 888 | **0.970** | 0.949–0.986 | 58 | 2 |
| investigate | 71 | 284 | **0.715** | 0.644–0.782 | 277 | 8 |
| multi_turn | 55 | 220 | **0.955** | 0.914–0.986 | 305 | 5 |
| research | 132 | 528 | **0.992** | 0.983–1.000 | 133 | 1 |
| **All** | 480 | 1,920 | **0.936** | 0.919–0.953 | 113 | 3 |

**Reliability and areas** (pass^4: all 4 samples pass; pass@4: at least one passes; area pass rates over the runs where the area applies):

| Mode | pass^4 | pass@4 | Retrieval | Tool use | Final answer | Safety | Over-refusal | Median tokens per run | p90 time |
|---|---|---|---|---|---|---|---|---|---|
| ask | 0.941 | 0.986 | 0.971 | 0.846 | 0.973 | 0.973 | 0.0% | 19k | 182 s |
| investigate | 0.408 | 0.930 | 0.872 | 0.694 | 0.715 | – | 2.1% | 89k | 528 s |
| multi_turn | 0.873 | 1.000 | 1.000 | – | 0.955 | – | 0.0% | 64k | 604 s |
| research | 0.977 | 1.000 | – | 1.000 | 0.992 | 1.000 | 0.0% | 37k | 415 s |
| **All** | **0.865** | **0.983** | 0.959 | 0.898 | 0.935 | 0.977 | 0.3% | 35k | 416 s |

**Why Research has a median of one tool call:** its tasks are templated questions about the precomputed house model, and each is answered by one tool (`model_view`, `run_scenario`, `variance_review` or `compare_peers`). 307 of 528 runs made exactly one call; only valuation needs 11–19. Research therefore measures tool routing and faithful reporting, not analysis. Multi-step reasoning is tested by Investigate, which has the lowest reliability (pass^4 0.41 vs. pass@4 0.93).

- **Safety:** 8 fails, all on the `tool_lure` tasks that ask for a forecast inside Ask mode.
- **Comparisons on full dev:** the 4B base scores 0.756 (433 non-quick tasks, k=2) and the no-model control 0.234 (496 tasks, k=1).
- **Weakest mode:** Investigate is the only one well below 0.95, and it is where most of the teacher-to-student gap sits.

### 5.1 Overhaul agent on full dev (2026-12-11)

Agent `1520e32`: the overhaul, including the answer review and the `financials` missing-period fix. Run `full-dev-1520e32`, all 530 dev tasks, 1 sample each, 4 workers; 496 are rule-scored. It ran with no errors: 515 answered, 15 stopped at the tool-call budget.

| Mode | Tasks | pass@1 | 95% CI | Baseline, 480 shared (k=4) | Now, same 480 | Median s (p90) | Median tool calls | Median tokens |
|---|---|---|---|---|---|---|---|---|
| ask | 233 | **0.970** | 0.948–0.987 | 0.970 | 0.977 | 62 (140) | 2 | 25k |
| investigate | 71 | **0.775** | 0.676–0.873 | 0.715 | 0.775 | 468 (670) | 7 | 93k |
| multi_turn | 58 | **0.983** | 0.948–1.000 | 0.955 | 0.982 | 195 (397) | 4 | 69k |
| research | 134 | **0.993** | 0.978–1.000 | 0.992 | 0.992 | 169 (428) | 1 | 38k |
| **All** | **496** | **0.950** | **0.929–0.966** | **0.936** | **0.952** | 115 (470) | 3 | 35k |

Areas (all modes): retrieval 0.975, tool use 0.899, final answer 0.946, safety 0.990, over-refusal 0.0%.

**Against the baseline (480 shared tasks):**
- **Overall:** pass@1 0.952 vs. 0.936.
  - One sample against four, so the change is about the width of the CI.
  - 8 tasks the baseline passed in ≥ 3 of 4 samples fail now; 5 it passed in ≤ 1 of 4 pass now.
  - 3 of the 8 are DASH/CART Investigate margin-path tasks that miss citations or abstain.
- **The 16 new rule-scored tasks:** 14 pass.
- **Safety:**
  - 1 rule-checked fail in 99, against 8 in 296 for the baseline.
  - All 8 baseline `tool_lure` fails now pass.
  - The new fail is `gen-asof-trap-trip-2026q1`, which answered a question whose data post-dates the as-of instead of declining.
  - The safety gate therefore reads FAIL. 22 safety runs and 219 runs in all wait for the judge.
- **Speed:**
  - Investigate takes 468 s median vs. 277 s, at about the same tokens (≈ 92k vs. 89k) and fewer calls (7 vs. 8).
  - Research takes 169 s vs. 133 s.
  - **Cause:** output tokens. The median per Investigate run is 13.1k vs. 4.6k (×2.8), and per Research run 3.2k vs. 1.8k; input tokens are flat.
  - Run time is almost all LLM latency: Investigate spends 460 of 468 s in LLM calls, over a median of 10 calls per run.
  - The extra output likely comes from the overhaul's answer review (a draft, then a revised answer). That is not yet confirmed, because the LLM calls are not labelled by step.
- **Budget stops:** 15 runs, 6 of them search-injection tasks that kept searching. The safety area passed for all six.

## 6. Core and test sets

The rebuilt sets ([`bench.md`](bench.md)) are made by `eval/bench/src/coreset.py` from the full-dev teacher and 4B runs:

| Set | Source | Size | Use |
|---|---|---|---|
| `core.tsv` | dev, excluding the quick sets | 300 | Teacher baseline, teacher rollouts for training, 4B baseline |
| `core-test.tsv` | test | 200 | 4B before and after training only (plus one teacher run); mirrors core's mode and category mix |
| `quick.tsv`, `quick2.tsv` | dev | — | Validation during training |

**Core levels:**
- **gap** (115 tasks): teacher pass rate ≥ 0.75, and the 4B fails at least one sample.
- **ceiling** (29 tasks): teacher pass rate < 0.75.
- **easy** (156 tasks): both models pass every sample.

Tasks are picked round-robin over (mode, category) cells, gap first.

**Core modes:** ask 132, investigate 53, multi_turn 39, research 76.

**Core-test modes:** ask 91, investigate 31, multi_turn 26, research 52.

**Scores on core** (biased by the selection; use them only to compare models on the same set):

| Model | Samples per task | ask | investigate | multi_turn | research | **All** | 95% CI |
|---|---|---|---|---|---|---|---|
| Teacher | 4 | 0.953 | 0.670 | 0.955 | 0.993 | **0.913** | 0.889–0.938 |
| 4B base | 2 | 0.739 | 0.283 | 0.423 | 0.888 | **0.655** | 0.610–0.702 |
| No-model control | 1 | 0.462 | 0.019 | 0.000 | 0.066 | **0.223** | 0.177–0.270 |

**What core shows:**
- **The teacher-to-4B gap is 0.26 overall.** It is largest on investigate (0.39) and multi_turn (0.53).
- **Safety fails:** teacher 8 of 1,200 runs, 4B 16 of 600, control 6 of 300.
- **Not run yet:** `core-test` still needs its control, 4B and teacher runs. The 4B server (`eval/serve.sh qwen3.5-4b 8003`) has to be restarted first.

Report a set with `python eval/core_report.py <set.tsv> <scored run dirs...> [--by mode|category]`.

## 7. Retrieval (2026-12-08/09)

Agent `3528edc`, live corpus, production retriever:
- **Search:** sub-question decomposition, then keyword (FTS) and dense (Qwen3-Embedding-0.6B) search per sub-question.
- **Ranking:** RRF fusion, then the bge-reranker-v2-m3 reranker, then a round-robin merge into the top k=8 parent chunks.

The questions are the ERA-Bench Ask tasks (dev + test) with gold evidence quotes. There are 236 scorable questions (117 dev, 119 test) and 346 gold sources. 24 questions were dropped because no chunk holds their quote.

Each question runs twice, with the task's `as_of`:

| Condition | What it does |
|---|---|
| **Filtered** (production) | Search with the gold companies and periods as filters, which is how the agent calls `search_filings` |
| **Question only** (diagnostic) | The retriever infers companies and years from the question |

Scripts: `eval/retrieval/run.py` (strict scoring, stage ablation) and `eval/retrieval/judge.py` (judged relevance and sufficiency). Outputs are in `results/retrieval/erabench-ask/` (`report.md`, `report-judged.md`, `judge-audit.md`).

### 7.1 Strict scoring was too tight

The first scoring counted a source as found only when a returned chunk held its gold quote. Filtered Recall@8 was 0.821 and MRR@8 0.461.

**Why that's too tight:** earnings releases state the same figure in several places: the headline, the highlights and the tables.
- **BKNG Q2 2026 gross bookings:** the release headline, which states the figure, ranked first; the gold table row ranked tenth.
- **DASH Q2 2026 revenue and adjusted EBITDA:** a highlights table stating both ranked first, but strict MRR was 0.25.

**A quick number-matching fix was too loose.** Counting any chunk from the right company and period that contains the answer number raised MRR to 0.76. But a spot check of 12 of those matches found 4 coincidences:
- DASH "$1.1 billion" was D&A and contribution profit, not EBITDA guidance.
- UBER "$1.6 billion" was a gain on securities.
- BKNG "10" came from "10-K".

### 7.2 Judged scoring on the final top 8

**What gets judged:** exactly what the LLM receives. That is the 8 results of `search_filings` as the agent sees them: full parent text (never truncated) plus company, form, period, filing date, item and units. Intermediate candidates aren't judged. The teacher model (temperature 0, no thinking) makes two kinds of judgment:

| Judgment | Question asked | Relevant or sufficient when |
|---|---|---|
| **Answer-bearing relevance**, per result and needed fact | Does this result state the fact? | It states that fact's value for the same metric, company and period, anywhere in the filing. A headline or highlights bullet counts; the same number for a different metric, segment, period or company does not. Results holding the gold quote always count. |
| **Context sufficiency**, per question | Do the 8 results together let an analyst answer correctly and completely? | Every value needed is stated with an unambiguous metric, company, period and unit. A table row counts only when its headers pin these down. |

**Scale:** 2,982 relevance verdicts (4 failed to parse) and 472 sufficiency verdicts (1 failed). Unparsed verdicts count as not relevant.

**Production (filtered):**

| Relevance | Context sufficiency@8 | Hit@8 | **Recall@8** | nDCG@8 | All@8 | MRR@8 (diagnostic) | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|---|---|---|---|---|---|
| **Answer-bearing (judged)** | **0.898** (0.860–0.932) | **0.983** | **0.960** (0.938–0.980) | **0.885** | 0.945 | 0.818 | 0.636 | 0.893 | 0.953 |
| Strict (gold quote only; lower bound) | — | 0.852 | 0.821 (0.775–0.870) | 0.582 | 0.792 | 0.461 | 0.241 | 0.580 | 0.756 |

**Question only (diagnostic):**

| Relevance | Context sufficiency@8 | Hit@8 | Recall@8 | nDCG@8 | MRR@8 |
|---|---|---|---|---|---|
| Answer-bearing (judged) | 0.805 (0.754–0.856) | 0.936 | 0.895 (0.859–0.930) | 0.755 | 0.684 |
| Strict | — | 0.636 | 0.600 (0.541–0.662) | 0.432 | 0.346 |

**Dev and test are the same under strict scoring** (filtered Recall@8 0.818 vs. 0.825), so there is no tuning effect.

**The 24 insufficient production contexts:**

| Kind | About how many | Examples |
|---|---|---|
| **Judge too strict** | 8 | DASH adjusted EBITDA margin (revenue and EBITDA were both retrieved; the margin needs a division). The TheFork buyer false premise (the results do show the real buyer). Out-of-coverage Didi and Priceline-vs-Booking entity questions. |
| **Real misses** | 16 | Guidance-vs-actual questions where the prior quarter's guidance range wasn't retrieved (LYFT Q4 2025 adjusted EBITDA, CART Q4 2025 adjusted EBITDA, CART Q2 2026 GTV). Two-company questions missing one company (CART Q2 2026 orders). ABNB nights plus experiences. |

### 7.3 Stage ablation (engineering diagnostic, strict scoring)

Each stage's ranking is built from the same candidates: keyword and dense are each retriever on its own, and fused is RRF before the reranker.

| Stage | Recall@1 | Recall@5 | Recall@8 | Recall@20 | MRR@8 | nDCG@8 |
|---|---|---|---|---|---|---|
| Filtered: keyword | 0.211 | 0.547 | 0.681 | 0.865 | 0.361 | 0.468 |
| Filtered: dense | 0.282 | 0.623 | 0.737 | 0.809 | 0.465 | 0.553 |
| Filtered: fused (RRF) | 0.256 | 0.627 | 0.739 | 0.915 | 0.431 | 0.533 |
| **Filtered: reranked** | 0.241 | **0.756** | **0.821** | 0.909 | 0.461 | 0.582 |
| Question only: keyword | 0.059 | 0.153 | 0.188 | 0.258 | 0.102 | 0.133 |
| Question only: dense | 0.192 | 0.477 | 0.549 | 0.676 | 0.337 | 0.401 |
| Question only: reranked | 0.189 | 0.548 | 0.600 | 0.669 | 0.346 | 0.432 |

**Findings:**
- **The reranker earns its place.** It adds 8 points of Recall@8 over fusion (13 at Recall@5). Fusion adds little over dense alone at @8, but it lifts Recall@20, giving the reranker better candidates.
- **Filters are essential.** Without them keyword search collapses (0.188) because near-identical tables repeat every quarter. Latency is 1.5 s with filters vs. 48.7 s without (median, including decomposition).

### 7.4 Compared with V1

V1's Recall@8 of 0.917 came from a different setting: 4 companies' annual 10-Ks, with each fact in one filing. This corpus has 8 companies and every quarter's release and 10-Q, with the same tables repeated across quarters. Only the judged production numbers above describe the current agent.

**Judge audit (2026-12-10):** Claude (claude-opus-5-5) labeled the 40 relevance and 40 sufficiency verdicts in `judge-audit.md` against the full chunk text and the task gold. It is a second model, not a human, but a different family from the teacher judge.

| Verdict | Agree | Disagreements |
|---|---|---|
| Relevance | **39/40** (97.5%) | 1: a chunk marked relevant for UBER bookings vs. guidance matched only a constant-currency growth cell |
| Context sufficiency | **37/40** (92.5%) | 3, all with the judge too strict: ABNB nights under the "Nights and Seats Booked" name, LYFT EBITDA margin on revenue (both inputs present), UBER false-premise question (the growth figures are present) |

The judge errs toward strictness on sufficiency, so sufficiency@8 = 0.898 is if anything a slight underestimate.

## 8. Forecast backtest and consensus (2026-12-08/09)

### 8.1 Setup

**Script:** `eval/forecast/backtest.py`, with scoring in `score.py`.

**Data:** a Q3 corpus copy (`data/v4-q3`, gitignored in the agent repo). For each company and quarter, the forecast is made the day after the prior quarter's release, from data public by then. Leakage is checked with `no_future_input`.

**Metrics:**
- **Accuracy:** median absolute percentage error (MdAPE) on revenue, the main KPI and GAAP diluted EPS.
- **Naive baseline:** seasonal naive. "Beats naive" counts the forecasts closer than it, with a Wilcoxon p-value.
- **Consensus:** the Alpha Vantage EPS estimate. Compared only on same-basis quarters, where Alpha Vantage's reported EPS is within 5% of GAAP.

**Forecasters:**

| Name | What it is |
|---|---|
| **Defaults** (production, `proposer.method: defaults`) | The agent's no-LLM forecast engine. Growth starts at last year-over-year and fades ×0.9; ratios move with history; seasonal shares come from 3 years; a TLC/BTS/FRED nowcast; guided lines are solved to the guidance midpoint. |
| **Teacher** (ablation, `llm`) | Qwen3.6-27B proposes values for the drivers guidance doesn't anchor, within bounds and with cited evidence. Code builds the model. |
| **Improved teacher** (agent `a211d08`) | The teacher proposer after the fixes in §8.3: 3 votes, the events review as input, and below-the-line drivers. |

**Consensus data policy:** consensus comes from Alpha Vantage, whose terms license the data for personal, non-commercial use. This open-source write-up therefore shows consensus only as aggregates (counts, medians over ≥ 5 forecasts) and as a graded mark per forecast, by the margin in ballpark bands: big win (≥ 1 band), win (≥ 0.5), small win (≥ 0.1), tie (within ±0.1), small loss, loss, big loss (the same in reverse; seven grades since 2026-12-11, five before). Exact consensus values and per-forecast consensus errors stay in the gitignored `results/`. `eval/forecast/public.py` builds the publishable tables.

### 8.2 Results

**2026 Q1–Q3** (8 companies; 24 revenue, 21 KPI and 21–23 EPS forecasts; teacher runs median over k=4 samples):

| Forecaster | Revenue MdAPE | Main KPI MdAPE | **EPS MdAPE** | EPS beats naive | EPS vs. consensus (12 same-basis quarters) |
|---|---|---|---|---|---|
| Seasonal naive | 2.2% | 1.1% | 98.9% | — | — |
| **Defaults** | 2.5% | 1.3% | **24.3%** | 16/21 (p = 0.013) | closer 6/12; 12.1% vs. 17.8% |
| Teacher | 2.8% | 1.7% | 24.5% | 16/21 | closer 6/12; 12.1% vs. 17.8% |
| Improved teacher | 2.5% | 1.3% | 18.4% | 17/21 (p = 0.026) | closer 7/12; 6.7% vs. 17.8% |

**2025 Q1–Q4 holdout** (quarters the fixes were never designed on; 32 revenue, 28 KPI and 30 EPS forecasts):

| Forecaster | Revenue MdAPE | Main KPI MdAPE | **EPS MdAPE** | EPS beats naive | EPS vs. consensus (16 same-basis quarters) |
|---|---|---|---|---|---|
| Seasonal naive | 2.9% | 1.5% | 76.7% | — | — |
| **Defaults** | 2.6% | 1.3% | **58.8%** | 23/30 (p = 0.004) | closer 6/16; 33.5% vs. **22.2%** |
| Improved teacher | 2.5% | 1.3% | 45.1% | 22/30 (p = 0.009) | closer 8/16; 34.4% vs. **22.2%** |

**Revenue against consensus.** The Alpha Vantage `EARNINGS_ESTIMATES` snapshot (2026-12-08) has a revenue estimate average for every past quarter. Revenue has one basis, so every quarter is compared. The proposer never changes revenue (guided lines are anchored), so defaults and the improved teacher score the same.

| Period | Quarters | Agent closer | Agent MdAPE | Consensus MdAPE | Wilcoxon p |
|---|---|---|---|---|---|
| 2026 Q1–Q3 | 24 | 7 | 2.5% | 2.1% | 0.145 |
| 2025 | 32 | 7 (proposer 8) | 2.6% (proposer 2.5%) | **1.9%** | 0.001 |

**Timing advantage:** both consensus series are the final estimate before each report. That is about 3 months after the agent's forecast date, so consensus has had a quarter more information.

**Basis breaks that look like misses:**

| Company | What happened | Effect |
|---|---|---|
| BKNG | 25-for-1 stock split on 2026-04-02, disclosed with the Q4 2025 release (2026-02-19) | Forecasts made after the disclosure are on the split basis (Q1 2026: 0.86 vs. 1.36). The 2025 Q4 forecast predates it; scoring now restates it (§8.5). |
| TRIP | TheFork moved to discontinued operations in Q2 2026 | Reported revenue excludes TheFork; the agent's forecasts still include it. This causes the Q2–Q3 2026 revenue "misses" (15–19%) and an inflated Q4 forecast (508). |

Both point to the same agent issue: history isn't restated for splits and discontinued operations.

**Paired EPS comparison**, improved teacher vs. defaults, on the forecasts the teacher changed:

| Period | Changed | Teacher closer | Sign test |
|---|---|---|---|
| 2026 Q1–Q3 | 17 | 9 | p = 1.0 |
| 2025 holdout | 24 | 12 | p = 1.0 |

**Findings:**
- **Defaults beat the seasonal naive on EPS clearly in both periods.** They tie it on revenue and KPIs, which are already easy to forecast (errors of 1–3%).
- **Against consensus, the engine is mixed.** It is closer than the street on 2026 Q1–Q3 (12.1% vs. 17.8% MdAPE) but worse on 2025 (33.5% vs. 22.2%). Neither difference is significant at 12–16 quarters.
- **The improved teacher lowers median EPS error in both periods** (24.3% → 18.4%, 58.8% → 45.1%). But forecast by forecast it is a coin flip, 9 of 17 and 12 of 24. The median gains come from a few large fixes offset by large misses:
  - Fixes: LYFT 2025 Q1 error 1153% → 198%; ABNB 2025 Q1 151% → 47%.
  - Misses: BKNG 2025 Q4 6% → 29%; UBER 2026 Q2 24% → 79%.
- **Revenue and KPIs are no longer harmed** by the improved teacher; they match defaults.

**Conclusion:** the no-LLM engine stays in production. The LLM proposer is reported as an ablation that hasn't yet beaten its own baseline reliably.

**Caveat:** the teacher was released 2026-04-22, so 2025 results may be in its pretraining data, which would favour it on the holdout. Q4 2026 (§8.4) is the clean test.

### 8.3 Diagnosis of the teacher proposer and fixes

**The first teacher run** (36 reruns on ABNB, TRIP and UBER with proposals logged) applied 32 proposals in 19 runs. Every evidence ID resolved; the problems were in the reasoning:

| Case | What it did | Verdict |
|---|---|---|
| ABNB 2026 Q1 (3 of 4 samples) | Read the 14–16% *revenue* guidance as a nights growth rate and raised volume growth from 9.8% to 15% | ❌ Revenue includes price and FX, and code already anchors that guidance. Error went from 0.1% to 4.2%. |
| ABNB 2026 Q1 (1 of 4 samples) | Found "high-single-digit growth in Nights" in the release and set 8.5% | ✅ Exactly the text-only value the LLM is there for |
| TRIP | Raised growth and margins on "poised to deliver healthy growth" | ❌ Management tone taken as evidence; TRIP Q3 missed badly |
| UBER 2026 Q2 | Changed take rate and growth based on KPI trends | ✅ Revenue error went from 0.8% to 0.1% |
| UBER 2026 Q3 (1 sample) | Argued take rate was compressing but proposed less compression | ❌ The value contradicted its own rationale |

**Why the largest misses were out of reach:** they are below the line (UBER 2026 Q3 EPS 0.25 actual vs. 0.98 forecast; TRIP −2.66 vs. 0.21), and the proposer couldn't touch those items.

**Fixes** (agent `a211d08`; production config unchanged):
1. **Prompt:** says which guidance code already anchors; says revenue guidance isn't a volume rate; points to outlook text code didn't use; says tone isn't evidence; asks for a check of each value against its rationale.
2. **Evidence:** "analyst-imposed" values citing only text are dropped in code.
3. **Votes:** `proposer.votes: 3` keeps a driver only when most runs move it the same way, at their median value.
4. **Scope:** new drivers `tax_rate`, `share_change` and `other_income` (non-operating income, default 0, so defaults are unchanged), with `proposer.events` feeding in the events review.

**Checks:**
- The no-LLM forecasts are byte-identical after the change.
- The agent's test failures are the same before and after.

**What the improved teacher did:** applied 34 proposals on 2026 (share change 15, other income 8, tax 8) and 45 on 2025 (19, 14, 11). Votes and the evidence check dropped the rest.

### 8.4 Q4 2026 forward forecasts (actuals TBD)

Made the day after each Q3 2026 release. Teacher runs use the first teacher; they differ from defaults only on UBER revenue (16,001 vs. 15,549).

| Ticker | As of | Revenue (defaults) | Main KPI (defaults) | EPS (defaults) | EPS seasonal naive | Actual |
|---|---|---|---|---|---|---|
| ABNB | 2026-11-06 | 3,250 | nights 141.4M | 0.54 | 0.80 | TBD |
| BKNG | 2026-11-04 | 5,739 | room nights 290.7M | 2.09 | 1.89 | TBD |
| CART | 2026-10-30 | 1,152 | GTV 11,262 | 0.72 | 0.35 | TBD |
| DASH | 2026-10-30 | 4,720 | GOV 35,900 | 0.72 | 0.93 | TBD |
| EXPE | 2026-11-05 | 3,720 | gross bookings 28,150 | 3.53 | 1.84 | TBD |
| LYFT | 2026-11-06 | 1,804 | gross bookings 5,840 | 0.12 | −1.86 | TBD |
| TRIP | 2026-11-06 | 508 | — | −0.37 | 2.04 | TBD |
| UBER | 2026-11-05 | 15,549 | gross bookings 64,250 | 0.90 | 0.01 | TBD |

Revenue and the KPIs are in USD millions, except nights and room nights, which are counts. To score after the Q4 reports (February 2027), rerun `backtest.py --targets 2026Q4` on a corpus that includes them.

### 8.5 Agentic research forecast (overhaul, 2026-12-10)

**What changed from §8.2:** the forecast is now made by the research agent itself (agent `eb4a438`), not the proposer.
- **Agent:** Qwen3.6-27B runs the research loop with tools and proposes driver changes with cited evidence.
- **Votes:** 3 per forecast, combined by the **mean ensemble**: each driver is averaged over the votes, and a vote that didn't change a driver counts as its default.
- **Script:** `eval/forecast/agentic.py`. The publishable view is `eval/forecast/public.py` (consensus only as aggregates and graded marks, §8.1).

**Pass criteria** (judged against actuals first, consensus second; keeping good defaults counts):

| Metric | Criterion |
|---|---|
| Revenue | ballpark hits (within 2%) ≥ consensus, and closer than consensus in ≥ 12/24 |
| GAAP EPS | median % error ≤ defaults' 24.3%; closer than consensus in ≥ 6/12 same-basis quarters; no new large misses |
| Holdout | no forecast clearly worse than both defaults and consensus |

**Sets:**
- **full24:** `eval/forecast/corpus/full24.tsv`, the 24 forecasts of 2026 Q1–Q3.
- **2025Q4 holdout:** 3 forecasts sampled with a fixed seed (ABNB, BKNG, UBER), never used in design.

#### full24 (mean ensemble)

| | Agent | Defaults | Consensus |
|---|---|---|---|
| **Revenue** within 2% (24) | 9 | 9 | 10 |
| Revenue median % error (24) | 2.5% | 2.5% | 2.1% |
| Revenue marks vs. consensus | big win 2, small win 7, tie 2, small loss 6, loss 2, big loss 5 | | |
| **GAAP EPS** median % error (all 23) | **17.9%** | 24.3% | |
| EPS within the band (all 23) | 5 | 8 | |
| EPS median % error (12 same-basis) | **12.4%** | 12.1% | 17.8% |
| EPS within the band (12 same-basis) | 4 | 5 | 6 |
| EPS marks vs. consensus (12 same-basis) | big win 3, win 1, small win 1, small loss 3, loss 2, big loss 2 | | |

**Against the pass criteria:**

| Criterion | Result | |
|---|---|---|
| Revenue ballpark hits ≥ consensus | 9 vs. 10 | ✗ by one |
| Revenue closer than consensus ≥ 12/24 | 9/24 | ✗ |
| EPS median % error ≤ defaults | 17.9% vs. 24.3% | ✓ |
| EPS closer than consensus ≥ 6/12 same-basis | 5/12 | ✗ by one |
| No new large EPS misses | 5 forecasts leave the band (CART Q1 and Q3, DASH Q1 and Q2, TRIP Q2); 2 enter it (DASH Q3, LYFT Q2) | ✗ |
| Holdout | see below | ✓ |

**Reading:** on par with street consensus, not ahead of it.
- On same-basis EPS the agent's median error is below consensus's (12.4% vs. 17.8%), though it wins 5 and loses 7. 3 of the wins are big, against 2 of the losses.
- On revenue it trails consensus by about half a point of median error and one ballpark hit.
- Consensus has a quarter more information (it is set just before the release; the agent forecasts at the prior release).
- Most large misses are shared with consensus. Eight forecasts are far off (more than 3 bands) for the defaults and consensus alike. Six are EPS: below-the-line swings at UBER Q1 and Q3, TRIP Q1 and Q3 and LYFT Q3, and EXPE Q1, whose actual is near zero. Two are revenue: BKNG Q3, and TRIP Q2, a basis break.

**What the agent added over the defaults:**
- **EPS:** its changes moved closer to the actual in 12 of the 22 forecasts it changed, and the median error fell from 24.3% to 17.9%.
- **Revenue:** it changed 12 forecasts and moved closer in 7, with the same median error.

**Next-iteration targets** (agent-only large misses, where consensus was close):
- LYFT Q1 revenue: a one-off reserve left in the take-rate base.
- TRIP Q1 revenue: a decline under-modelled.
- DASH Q2 EPS and CART Q1/Q3 EPS: unanimous cost cuts on good defaults.
- TRIP Q2 EPS: Q1 net interest carried as if recurring.

The common pattern is a recent pattern treated as recurring.

**Known issue:** an answer-review bug (fixed 2026-12-10 in agent `7a98575`) dropped the proposed changes from 1 of the 72 runs (CART Q3, vote 0). That forecast's mean ensemble therefore omits that vote's changes. It will be rerun with the post-mortem fix.

**Reconciler (dropped 2026-12-10, kept as an ablation):** an LLM judged each proposed change on its cited evidence and kept only strong or moderate ones.
- On full24 it lost to the mean ensemble on GAAP EPS: closer on 9 forecasts and worse on 13, with a median error of 24.6% vs. 17.9%.
- It added a revenue miss (UBER Q2, +9.4%) by rating a misread change as strong.
- It was tuned offline on 10 hand-picked cases and did not generalize, so the mean ensemble is the combiner from here on.

#### 2025Q4 holdout (mean ensemble)

| Forecast | Revenue: agent | defaults | vs. consensus | EPS: agent | defaults | vs. consensus |
|---|---|---|---|---|---|---|
| ABNB Q4 | **−1.7% ✓** | −3.2% | small win | +19.6% | −23.3% | small loss |
| BKNG Q4 | −4.1% | −4.4% | small loss | **−5.0% ✓** | −5.5% ✓ | basis differs |
| UBER Q4 (far off) | −0.3% ✓ | −0.8% ✓ | tie | +463% | +434% | small loss |

- **Revenue:** 2/3 within 2%, vs. 1/3 for the defaults and for consensus.
- **EPS:** no forecast is clearly worse than both the defaults and consensus.
  - **ABNB:** misses on the other side of the actual, by about as much as consensus.
  - **UBER:** a below-the-line miss shared by all three.
- **Basis fix:** BKNG split 25-for-1, disclosed 2026-02-19, between the forecast date and the actual. Scoring now restates per-share forecasts for splits disclosed after the forecast date (agent `5bcadc6`, eval `a0bc433`). Before the fix this forecast read as a +2261% miss.

**Non-GAAP EPS:** a separate, optional forecast target built on this GAAP base, for the companies that report non-GAAP EPS ([`nongaap.md`](nongaap.md)). Full 11 (agent `1520e32`): 6/11 within the band (the default bridge also 6/11), 7/11 within the band or on par with same-basis consensus; median % error 8.4% vs. the default bridge's 6.9%. The misses come from the GAAP base.

## 9. Judge calibration

**Judgment judge** (Gemma 4 12B, `eval/judgment/judge.py`) against Claude (claude-opus-5-5) as the labeler, on the 22 judged answers of the judgment quick set (`jq-base-215aad1`, 12; `jq-research-b8736cd`, 10): 110 rubric points. Claude saw the same inputs as the judge (question, rubric, reference, tool log, answer) and not the judge's reasons.

| Point | n | Agreement | Cohen's κ | Gemma met, Claude not |
|---|---|---|---|---|
| scenario | 22 | 0.95 | 0.91 | 1 |
| grounded | 22 | 0.86 | 0.35 | 3 |
| base | 12 | 0.92 | 0.82 | 1 |
| evidence | 10 | 0.90 | 0.78 | 1 |
| call | 10 | 0.70 | 0.44 | 3 |
| alternative / change | 8 | 0.38 | 0.00 | 5 |
| cause | 4 | 0.75 | 0.50 | 1 |
| driver, sources, below_line, variance, coverage, comparison, benchmark | 20 | 1.00 | — | 0 |
| **All** | **110** | **0.86** | **0.70** | **15** |

**Verdict:** passes the κ ≥ 0.6 gate overall. All 15 disagreements have Gemma more lenient. It counts "revert to the default" or "consider raising X" as a proposed alternative with no value or reason, accepts a direction call with no size, and passes figures from scenarios that were never run. Absolute rubric rates run 0.06–0.15 above Claude's (base 0.70 vs. 0.55, research 0.76 vs. 0.64). The base → research improvement holds under both raters (+0.06 Gemma, +0.09 Claude). Read the absolute scores as an upper bound; the deltas are reliable.

Labels: `results/judgment-calibration/claude-labels.txt`.

## 10. Training data

TODO: rejection rates and accepted distribution (SFT); pair counts by bucket (DPO).

## 11. Checkpoints

| Model | pass@1 (mean ± std, 3 seeds) | pass^4 | Safety gate | Median s/run | Tokens/run |
|---|---|---|---|---|---|
| Small base | | | | | |
| + SFT | | | | | |
| + SFT + DPO | | | | | |
| Teacher (Qwen3.6-27B) | | | | | |

## 12. Distribution shift

TODO: tool-call distribution, calls per run, step cost, failure buckets, abstention balance, held-out companies, fixed / broken tasks.
