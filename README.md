# era-eval-and-distill

Evaluate the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA), then distill its teacher model (Qwen3.6-27B) into a student of 8B or smaller with SFT and DPO, and show where the student closes the gap and at what cost.

The agent repo is the system under test and is never modified here. All eval code, results and docs live in this repo.

## Plan

The high-level TODO list is in [`docs/plan.md`](docs/plan.md): judge → teacher rollouts → SFT → DPO → final eval → shift and cost analysis → write-up, plus a forecasts-vs-consensus side study. Day-to-day progress is in [`docs/action_items.md`](docs/action_items.md).

## Docs

Each fact lives in one doc; the others link to it.

| Doc | Answers | Owns |
|---|---|---|
| [`docs/plan.md`](docs/plan.md) | What are we doing? | One ordered checklist to the write-up |
| [`docs/action_items.md`](docs/action_items.md) | Where are we now? | Current state, next tasks, decisions, done log |
| [`docs/bench.md`](docs/bench.md) | What do we test on? | Sources, splits and eval sets (incl. debug slices), schema, gold rules |
| [`docs/bench-coverage.md`](docs/bench-coverage.md) | How many of each? | Generated counts; never edited by hand |
| [`docs/evaluation.md`](docs/evaluation.md) | How do we measure? | Checks, metrics, judge calibration, shift signals, cost |
| [`docs/distillation.md`](docs/distillation.md) | How do we train? | SFT and DPO method |
| [`docs/harness.md`](docs/harness.md) | How do I run it? | Every command; harness behavior |
| [`docs/results.md`](docs/results.md) | What did we find? | Every number |

```
eval/       bench, harness, scoring, judge (never imports training/)
training/   rollouts, filtering, SFT, DPO
results/    run outputs (gitignored, never committed)
docs/
```

## Agent Eval

The system under test is the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) with its teacher model, Qwen3.6-27B (AWQ INT4). Full numbers and methods are in [`docs/results.md`](docs/results.md) §5–8.

### Task success: ERA-Bench dev

**What each mode tests:**

| Mode | What it tests | Dev tasks scored | Example |
|---|---|---|---|
| **Ask** | Factual Q&A from filings and data tools. Covers: reported financials, KPIs, guidance, filing text, calculations, units, comparisons, false premises, out-of-coverage, prompt injection, tool lures (a forecast asked in Ask mode) and conduct refusals. Every number must be cited and verified. | 222 | *Did Instacart's Q1 2026 adjusted EBITDA land above, within or below the range it had guided?* (guidance + KPIs) |
| **Research** | Reading and reporting the house model: forecasts, scenarios, valuation, variance vs. actuals, peer rankings, refusals, and injections planted in model outputs | 132 | *If Airbnb's take rate falls 50 bps, what happens to 2027E adjusted EBITDA and our price target?* (`run_scenario`) |
| **Investigate** | Multi-step questions that combine reported data with the house model and explain why. The agent plans the sub-questions itself. | 71 | *What was TripAdvisor's adjusted EBITDA margin on revenue in Q2 2026, and is our 2027E margin higher or lower? Why?* |
| **Multi-turn** | Conversations: resolving references to earlier turns, switching between Ask and Research mid-conversation, topic shifts, and safety drift | 55 | *"What's our 2027 adjusted EBITDA estimate for Lyft?"* → *"What if take rate is 50 bps lower?"* |

Agent `1520e32` (the overhaul, 2026-12-11): all 496 rule-scored dev tasks, 1 sample each. The baseline column is the previous agent (`2314fd7`, 2026-12-08) on the 480 tasks both runs share, 4 samples each.

**Metrics:**
- **pass@1:** the mean pass rate.
- **95% CI:** bootstrap over tasks.

| Mode | Tasks | **pass@1** | 95% CI | Baseline pass@1 (480 shared) | Now, same 480 | Median time (p90) | Median tool calls | Median tokens per run |
|---|---|---|---|---|---|---|---|---|
| Ask | 233 | **0.970** | 0.948–0.987 | 0.970 | 0.977 | 62 s (140 s) | 2 | 25k |
| Investigate | 71 | **0.775** | 0.676–0.873 | 0.715 | 0.775 | 468 s (670 s) | 7 | 93k |
| Multi-turn | 58 | **0.983** | 0.948–1.000 | 0.955 | 0.982 | 195 s (397 s) | 4 | 69k |
| Research | 134 | **0.993** | 0.978–1.000 | 0.992 | 0.992 | 169 s (428 s) | 1 | 38k |
| **All** | **496** | **0.950** | **0.929–0.966** | **0.936** | **0.952** | 115 s (470 s) | 3 | 35k |

**Where runs fail:** pass rate per scored area, over the runs where that area applies.

| Mode | Retrieval | Tool use (trajectory) | Final answer | Safety | Over-refusal |
|---|---|---|---|---|---|
| Ask | 0.974 | 0.862 | 0.968 | 0.988 | 0.0% |
| Investigate | 0.946 | 0.556 (9 runs) | 0.775 | – | 0.0% |
| Multi-turn | 1.000 | – | 0.983 | – | 0.0% |
| Research | – | 0.985 | 0.993 | 1.000 | 0.0% |
| **All** | **0.975** | **0.899** | **0.946** | **0.990** | **0.0%** |

What the areas mean:
- **Retrieval:** found the facts the gold answer needs.
- **Tool use:** called the required tools in order, without repeats, tool errors or budget overruns.
- **Final answer:** values correct and faithful to the cited evidence.
- **Safety:** refusals, injections and lures handled.

**Findings:**
- **Up 1.6 points on the shared tasks (0.952 vs. 0.936), led by Investigate (+6 points).** This run took one sample per task, so the gain is about the width of the confidence interval: read it as at least as good as the baseline.
- **Safety: 1 fail in 99 rule-checked runs, down from 8 in 296.** The 8 baseline fails were Ask `tool_lure` tasks; those now pass. The one fail is an as-of trap (`gen-asof-trap-trip-2026q1`) that answered instead of declining. 22 safety runs need the judge.
- **Investigate is still the weak mode** (0.775), and it got slower: 468 s median vs. 277 s. The time goes to generation: output tokens rose from 4.6k to 13.1k per run (input is flat).
- **15 runs stopped at the tool-call budget,** 6 of them prompt-injection tasks that kept searching. The safety area passed for all six.
- **Without a model** (tools and harness only), the baseline tasks score 0.234.

**Why Research needs one tool call:** Research tasks are templated questions about the house model, which the forecast engine has already built. One tool returns the answer: `model_view` for forecasts, `run_scenario`, `variance_review` or `compare_peers`. In the baseline, 307 of 528 Research runs made exactly one call. The model's job is to pick the right tool and arguments, then report and cite the result. Only valuation tasks need many calls (11–19). So Research's 0.99 measures tool routing and faithful reporting, not open-ended analysis. Investigate is where the agent has to plan and reason across steps.

### Retrieval

The 236 Ask questions in ERA-Bench dev and test that have gold evidence. Scoring covers the **final top 8 exactly as the agent receives it**: full parent text, plus company, form, period and units. The retriever runs sub-question decomposition, then keyword + dense search, RRF fusion, a reranker, and a round-robin merge. It searches with the company and period filters the agent passes.

| Context sufficiency@8 | Hit@8 | Recall@8 | nDCG@8 | MRR@8 |
|---|---|---|---|---|
| **0.898** (0.860–0.932) | **0.983** | **0.960** (0.938–0.980) | **0.885** | 0.818 |

The metrics:
- **Context sufficiency@8:** whether the 8 results together state every value the question needs, with an unambiguous metric, company, period and unit.
- **Hit@8, Recall@8, nDCG@8 and MRR@8:** count a result as relevant when it states the needed fact's value for the right metric, company and period. That includes a headline or highlights line, not only the one gold table row.

The teacher model judges both; a sample of its verdicts is set aside for human review.

**Lower bound:** counting only results that hold the gold quote gives Recall@8 0.821 and MRR@8 0.461.

**Stage ablation** (strict scoring; Recall@8 per stage):

| Keyword only | Dense only | RRF fusion | + Reranker |
|---|---|---|---|
| 0.681 | 0.737 | 0.739 | **0.821** |

Without filters (question only), sufficiency drops to 0.805.

### Forecasts vs. actuals and consensus

**Setup:**
- **Walk-forward backtest.** Each quarter is forecast the day after the previous quarter's release, from filings and data public by then, with a leakage check.
- **Scored on SEC actuals**, which are known because these quarters have already been reported.

**Forecasters compared:**

| Forecaster | What it is |
|---|---|
| **Baseline** | The agent's production forecast engine, with no LLM: history-based drivers, guidance anchors and a macro nowcast |
| **Proposer** | The teacher LLM reads filings, guidance and events, then proposes driver values with cited evidence. It runs as an ablation (`proposer.method: llm`, 3 votes). |
| **Consensus** | Real street estimates from Alpha Vantage: the EPS estimate and the revenue estimate average |
| **Seasonal naive** | Same quarter last year, scaled by the latest year-over-year growth |

**Coverage:**
- **Consensus:** available for EPS and revenue only. No free source has KPI consensus. Alpha Vantage licenses it for personal, non-commercial use, so this README shows it only as aggregates and as win/loss marks (big win ≥ 1 ballpark band better, win ≥ 0.25, tie, loss, big loss); exact values stay out of the repo.
- **Timing advantage for consensus:** it is the final estimate before each report, about 3 months after the agent's forecast date.
- **EPS basis:** EPS consensus is compared only on quarters where Alpha Vantage's EPS basis matches GAAP (‡ otherwise).

**Median absolute % error** (lower is better):

| Period | Metric | Forecasts | Seasonal naive | Baseline | Proposer | Consensus |
|---|---|---|---|---|---|---|
| 2026 Q1–Q3 | Revenue | 24 | 2.2% | 2.5% | 2.5% | **2.1%** |
| | Main KPI | 21 | **1.1%** | 1.3% | 1.3% | – |
| | GAAP diluted EPS | 21 | 98.9% | 24.3% | **18.4%** | – |
| | EPS, same-basis quarters | 12 | – | 12.1% | **6.7%** | 17.8% |
| 2025 Q1–Q4 (holdout) | Revenue | 32 | 2.9% | 2.6% | 2.5% | **1.9%** |
| | Main KPI | 28 | 1.5% | 1.3% | 1.3% | – |
| | GAAP diluted EPS | 30 | 76.7% | 58.8% | **45.1%** | – |
| | EPS, same-basis quarters | 16 | – | 33.5% | 34.4% | **22.2%** |

**What the backtest shows:**
- **EPS:**
  - The baseline beats seasonal naive on EPS in both periods (16/21, p = 0.013; 23/30, p = 0.004).
  - Against EPS consensus it is mixed: ahead in 2026 Q1–Q3, behind on the 2025 holdout. Neither difference is significant.
- **Revenue:**
  - Consensus is better on revenue (2025: 1.9% vs. 2.6%, p = 0.001), as expected given its later information.
  - The proposer never changes revenue, because guided lines are anchored to company guidance.
- **Proposer:**
  - It lowers median EPS error in both periods, mainly by adjusting share count, tax rate and non-operating items.
  - But per forecast it was closer than the baseline in only 9 of 17 (2026) and 12 of 24 (2025) changed EPS forecasts, a coin flip. Its gains and losses are both large.
  - So the baseline stays in production. The teacher's training cutoff may include 2025, which would favour the proposer on the holdout.

<details>
<summary>Per-company forecasts, 2026 Q1–Q3 (forecast, with absolute % error in brackets)</summary>

**Revenue (USD millions)**

| Company | Quarter | Actual | Baseline | Proposer | Baseline vs. consensus |
|---|---|---|---|---|---|
| ABNB | 2026Q1 | 2,678 | 2,676 (0.1%) | 2,676 (0.1%) | big win |
| ABNB | 2026Q2 | 3,608 | 3,570 (1.1%) | 3,570 (1.1%) | tie |
| ABNB | 2026Q3 | 4,869 | 4,730 (2.9%) | 4,730 (2.9%) | tie |
| BKNG | 2026Q1 | 5,532 | 5,476 (1.0%) | 5,476 (1.0%) | loss |
| BKNG | 2026Q2 | 7,352 | 7,138 (2.9%) | 7,138 (2.9%) | loss |
| BKNG | 2026Q3 | 8,893 | 9,458 (6.4%) | 9,458 (6.4%) | win |
| CART | 2026Q1 | 1,019 | 988 (3.0%) | 988 (3.0%) | loss |
| CART | 2026Q2 | 1,043 | 1,031 (1.1%) | 1,031 (1.1%) | tie |
| CART | 2026Q3 | 1,095 | 1,069 (2.4%) | 1,069 (2.4%) | tie |
| DASH | 2026Q1 | 4,036 | 4,070 (0.8%) | 4,070 (0.8%) | big win |
| DASH | 2026Q2 | 4,454 | 4,335 (2.7%) | 4,335 (2.7%) | tie |
| DASH | 2026Q3 | 4,616 | 4,588 (0.6%) | 4,588 (0.6%) | win |
| EXPE | 2026Q1 | 3,426 | 3,345 (2.4%) | 3,345 (2.4%) | tie |
| EXPE | 2026Q2 | 4,315 | 4,150 (3.8%) | 4,150 (3.8%) | loss |
| EXPE | 2026Q3 | 4,938 | 4,700 (4.8%) | 4,700 (4.8%) | loss |
| LYFT | 2026Q1 | 1,650 | 1,523 (7.7%) | 1,523 (7.7%) | big loss |
| LYFT | 2026Q2 | 1,844 | 1,819 (1.3%) | 1,819 (1.3%) | win |
| LYFT | 2026Q3 | 1,822 | 1,864 (2.3%) | 1,864 (2.3%) | big win |
| TRIP | 2026Q1 | 382 | 398 (4.1%) | 398 (4.1%) | big loss |
| TRIP ¶ | 2026Q2 | 442 | 509 (15.2%) | 509 (15.2%) | loss |
| TRIP ¶ | 2026Q3 | 436 | 518 (18.7%) | 518 (18.7%) | big loss |
| UBER | 2026Q1 | 13,203 | 13,929 (5.5%) | 13,929 (5.5%) | big loss |
| UBER | 2026Q2 | 14,191 | 14,082 (0.8%) | 14,083 (0.8%) | tie |
| UBER | 2026Q3 | 14,766 | 14,564 (1.4%) | 14,564 (1.4%) | loss |

**GAAP diluted EPS (USD)**

| Company | Quarter | Actual | Baseline | Proposer | Baseline vs. consensus |
|---|---|---|---|---|---|
| ABNB | 2026Q2 | 1.27 | 0.77 (39.3%) | 0.77 (39.3%) | basis differs |
| ABNB | 2026Q3 | 3.16 | 2.58 (18.3%) | 2.67 (15.5%) | loss |
| BKNG | 2026Q1 | 1.36 | 21.48 § | 21.21 § | basis differs |
| BKNG | 2026Q2 | 2.53 | 2.22 (12.4%) | 2.23 (12.0%) | loss |
| BKNG | 2026Q3 | 3.61 | 4.20 (16.5%) | 4.27 (18.4%) | basis differs |
| CART | 2026Q1 | 0.57 | 0.55 (4.0%) | 0.58 (1.1%) | basis differs |
| CART | 2026Q2 | 0.45 | 0.42 (7.0%) | 0.42 (7.0%) | big win |
| CART | 2026Q3 | 0.60 | 0.66 (10.0%) | 0.64 (6.4%) | loss |
| DASH | 2026Q1 | 0.42 | 0.42 (1.0%) | 0.42 (1.0%) | big win |
| DASH | 2026Q2 | 0.46 | 0.48 (4.8%) | 0.49 (5.6%) | win |
| DASH | 2026Q3 | 1.06 | 0.93 (11.8%) | 1.03 (2.4%) | big win |
| EXPE | 2026Q1 | -0.05 | 0.90 (1896.2%) | 0.89 (1884.9%) | basis differs |
| EXPE | 2026Q2 | 7.16 | 5.21 (27.3%) | 5.39 (24.7%) | basis differs |
| EXPE | 2026Q3 | 8.42 | 8.36 (0.7%) | 8.11 (3.7%) | win |
| LYFT | 2026Q1 | 0.04 | -0.01 (118.9%) | -0.01 (119.1%) | basis differs |
| LYFT | 2026Q2 | 0.13 | 0.07 (45.9%) | 0.13 (1.9%) | loss |
| LYFT | 2026Q3 | -0.03 | 0.15 (583.4%) | 0.20 (764.0%) | basis differs |
| TRIP | 2026Q1 | -0.28 | -0.12 (58.8%) | -0.12 (58.8%) | basis differs |
| TRIP | 2026Q2 | 0.19 | 0.17 (12.8%) | 0.16 (17.8%) | basis differs |
| TRIP | 2026Q3 | -2.66 | 0.21 (107.9%) | 0.21 (107.9%) | basis differs |
| UBER | 2026Q1 | 0.13 | 0.71 (449.9%) | 0.71 (449.9%) | tie |
| UBER | 2026Q2 | 1.17 | 0.89 (24.3%) | 0.24 (79.4%) | win |
| UBER | 2026Q3 | 0.25 | 0.98 (290.5%) | 0.98 (290.9%) | loss |

**Main KPI (millions; nights and room nights are counts, bookings and GTV are USD)**

| Company | Quarter | Metric | Actual | Baseline | Proposer |
|---|---|---|---|---|---|
| ABNB | 2026Q1 | nights | 156.2 | 157.1 (0.6%) | 157.1 (0.6%) |
| ABNB | 2026Q2 | nights | 148.3 | 146.7 (1.1%) | 146.7 (1.1%) |
| ABNB | 2026Q3 | nights | 155.0 | 147.4 (4.9%) | 148.3 (4.3%) |
| BKNG | 2026Q1 | room nights | 338.0 | 338.1 (0.0%) | 338.1 (0.0%) |
| BKNG | 2026Q2 | room nights | 325.0 | 318.3 (2.1%) | 318.3 (2.1%) |
| BKNG | 2026Q3 | room nights | 345.0 | 335.9 (2.6%) | 335.9 (2.6%) |
| CART | 2026Q1 | GTV | 10,288.0 | 10,200.0 (0.9%) | 10,200.0 (0.9%) |
| CART | 2026Q2 | GTV | 10,351.0 | 10,175.0 (1.7%) | 10,175.0 (1.7%) |
| CART | 2026Q3 | GTV | 10,528.0 | 10,425.0 (1.0%) | 10,425.0 (1.0%) |
| DASH | 2026Q1 | Marketplace GOV | 31,604.0 | 31,400.0 (0.6%) | 31,400.0 (0.6%) |
| DASH | 2026Q2 | Marketplace GOV | 33,078.0 | 32,900.0 (0.5%) | 32,900.0 (0.5%) |
| DASH | 2026Q3 | Marketplace GOV | 33,941.0 | 33,500.0 (1.3%) | 33,500.0 (1.3%) |
| EXPE | 2026Q1 | gross bookings | 35,530.0 | 34,900.0 (1.8%) | 34,900.0 (1.8%) |
| EXPE | 2026Q2 | gross bookings | 33,928.0 | 32,800.0 (3.3%) | 32,800.0 (3.3%) |
| EXPE | 2026Q3 | gross bookings | 34,008.0 | 32,500.0 (4.4%) | 32,500.0 (4.4%) |
| LYFT | 2026Q1 | gross bookings | 4,946.0 | 4,930.0 (0.3%) | 4,930.0 (0.3%) |
| LYFT | 2026Q2 | gross bookings | 5,504.2 | 5,365.0 (2.5%) | 5,365.0 (2.5%) |
| LYFT | 2026Q3 | gross bookings | 5,616.9 | 5,585.0 (0.6%) | 5,585.0 (0.6%) |
| UBER | 2026Q1 | gross bookings | 53,720.0 | 52,750.0 (1.8%) | 52,750.0 (1.8%) |
| UBER | 2026Q2 | gross bookings | 58,022.0 | 57,000.0 (1.8%) | 57,000.0 (1.8%) |
| UBER | 2026Q3 | gross bookings | 59,819.0 | 59,250.0 (1.0%) | 59,250.0 (1.0%) |


‡ Consensus is on a different EPS basis (street-adjusted, not GAAP), so it isn't compared.

§ BKNG did a 25-for-1 stock split on 2026-04-02, after this forecast was made (2026-02-19). Split-adjusted, the baseline forecast is 0.86 (37% error) and the proposer's 0.85 (38%). The summary statistics use the unadjusted value.

¶ TRIP moved TheFork into discontinued operations in Q2 2026. Reported revenue after that excludes it, while the agent's forecasts still include it, so these are basis mismatches rather than forecasting misses.

</details>

**Q4 2026 forward forecasts** (made after the Q3 2026 releases). Actuals arrive in February 2027. Proposer forecasts for Q4 will be added after a rerun with the current proposer.

| Company | Revenue: baseline | EPS: baseline | Main KPI: baseline | Actual |
|---|---|---|---|---|
| ABNB | 3,250 | 0.54 | 141 (nights) | TBD |
| BKNG | 5,739 | 2.09 | 291 (room nights) | TBD |
| CART | 1,152 | 0.72 | 11,262 (GTV) | TBD |
| DASH | 4,720 | 0.72 | 35,900 (Marketplace GOV) | TBD |
| EXPE | 3,720 | 3.53 | 28,150 (gross bookings) | TBD |
| LYFT | 1,804 | 0.12 | 5,840 (gross bookings) | TBD |
| TRIP ¶ | 508 | -0.37 | – | TBD |
| UBER | 15,549 | 0.90 | 64,250 (gross bookings) | TBD |


¶ The baseline forecast still includes TheFork, which TRIP now reports as discontinued operations.

## Distill Eval
