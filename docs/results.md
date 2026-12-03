# Results

Placeholders (`x.xx`) unless noted. Methods are in [`evaluation.md`](evaluation.md) and [`posttraining.md`](posttraining.md). Test split unless noted.

## 0. Headline

| | |
|---|---|
| Retrieval hit@8 (dev) | 0.69 |
| Top small-model failures | `bad_args` `xx%`, `empty_result_answered` `xx%` |
| Small (8B): baseline → post-trained | `x.xx` → `x.xx` (`xx%` of 27B) |
| Targeted failure rates | `bad_args` `xx%` → `x%`, `empty_result_answered` `xx%` → `x%` |

## 1. Retrieval

Stale: from a run before the 2026-12-03 gold fixes; re-run pending. Dev, 163 queries; Qwen3-Embedding-0.6B + bge-reranker-v2-m3, hybrid with rewrite and fan-out, K=8. Runs write to `results/retrieval-baseline/dev/` (local, not committed).

| Mode | hit@1 | hit@5 | hit@8 | recall@8 | MRR | nDCG@8 |
|---|---|---|---|---|---|---|
| All | 0.25 | 0.59 | 0.69 | 0.54 | 0.38 | 0.39 |
| Ask | 0.27 | 0.55 | 0.66 | 0.56 | 0.37 | 0.40 |
| Investigate | 0.19 | 0.73 | 0.78 | 0.47 | 0.39 | 0.35 |

| Case | Task | Result | Read |
|---|---|---|---|
| Strong | Guidance (n=31) | hit@8 0.84 | |
| Low rank | `ask-dash-revenue-adj-ebitda-2026q2` | Hit at rank 7, recall 1/4 | Reranker underweights the table chunk |
| Wrong quarter | `ask-cart-revenue-adj-ebitda-2025q4` | 0/8; top hits are CART 2025Q1/Q3 releases | Period filter not applied |
| Wrong document | `ask-bkng-net-income-2026q2` | 0/8; 10-Q chunks instead of the release | Gold covers releases only |
| Weak categories | `unit_handling`, `reported_financials`, `operating_kpis` | hit@8 0.44, 0.56, 0.57 | Table-heavy chunks rank poorly |

## 2. Generation

| Model | Faithfulness, gold context | Faithfulness, full pipeline |
|---|---|---|
| Qwen3.6-27B | `x.xx` | `x.xx` |
| Qwen3.5-9B | `x.xx` | `x.xx` |
| Qwen3-1.7B | `x.xx` | `x.xx` |

## 3. Tool use

| Model | `no_tool_call` | `unknown_tool` | `wrong_tool` | `bad_args` | `empty_result_answered` | `ignored_tool_output` | `step_limit` | `stopped_early` |
|---|---|---|---|---|---|---|---|---|
| Qwen3.6-27B | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` |
| Qwen3.5-9B | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` |
| Qwen3-1.7B | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` | `x%` |

## 4. End to end

| Model | Quality | pass@1 | pass^3 | pass^5 | pass^8 |
|---|---|---|---|---|---|
| Qwen3.6-27B | `x.xx` | `x.xx` | `x.xx` | `x.xx` | `x.xx` |
| Qwen3.5-9B | `x.xx` | `x.xx` | `x.xx` | `x.xx` | `x.xx` |

## 5. Forecast accuracy

Real numbers. `defaults` proposer (no LLM), 8 companies, releases 2024Q4 to 2026Q1, next-quarter forecasts. Full table in `results/forecast/defaults/report.md` (local, not committed).

| Metric | Forecasts | Agent MdAPE | Naive MdAPE | Agent beats naive (95% CI) | Wilcoxon p |
|---|---|---|---|---|---|
| Revenue | 48 | 2.6% | 2.9% | 23/48 (35–62%) | 0.18 |
| Main KPI | 42 | 1.3% | 1.2% | 17/42 (27–56%) | 0.86 |
| Diluted EPS | 47 | 45.9% | 77.9% | 34/43 (65–89%) | <0.001 |

**EPS vs. consensus** (23 of 47 quarters on a matching basis):

| | Result |
|---|---|
| Agent closer than consensus | 10/23 (43%, 95% CI 26–63%) |
| MdAPE agent vs. consensus | 24.3% vs. 22.2% (Wilcoxon p 0.71) |
| Both missed by >10% | 13 (genuine surprises, e.g. UBER equity revaluations) |
| Agent missed, Street close | 5 (ABNB 25Q1–Q2, CART 25Q2, BKNG 26Q2, EXPE 25Q3) |
| Agent close, Street missed | 3 (CART 25Q3, 26Q2; DASH 26Q1) |

| Case | Actual | Agent | Consensus | Read |
|---|---|---|---|---|
| ABNB 2025Q3 EPS | 2.21 | 2.03 | 2.32 | Both close (8% vs. 5% APE) |
| CART 2025Q3 EPS | 0.51 | 0.53 | 0.79 | Beat the Street (4% vs. 55% APE) |
| CART 2025Q2 EPS | 0.41 | 0.26 | 0.39 | Agent-only miss (36% vs. 5% APE) |
| ABNB 2025Q1 EPS | 0.24 | −0.12 | 0.24 | Wrong sign; Street exact |

**Read:** revenue and KPI forecasts are no better than seasonal naive. EPS beats naive clearly and is statistically indistinguishable from consensus, but n is small. The five agent-only misses are the ones to investigate.

## 6. Root cause and model size

| Model | Retrieval | Tool | Reasoning | Quality | pass^4 |
|---|---|---|---|---|---|
| Qwen3.6-27B | `xx%` | `xx%` | `xx%` | `x.xx` | `x.xx` |
| Gemma-4-31B | `xx%` | `xx%` | `xx%` | `x.xx` | `x.xx` |
| Qwen3.5-9B | `xx%` | `xx%` | `xx%` | `x.xx` | `x.xx` |
| Qwen3-1.7B | `xx%` | `xx%` | `xx%` | `x.xx` | — |

## 7. Knobs

| Knob | Values | Δ quality |
|---|---|---|
| Top-K | 4/8/16 | `±x.xx` |
| Reranker | off/on | `±x.xx` |
| Max tool calls | 8/20 | `±x.xx` |
| Temperature | 0/0.7 | `±x.xx` |

## 8. Post-training

| Stage | Quality | Tool-call tags | Grounding tags | Numeric acc. | Step tags | pass^5 | % of 27B |
|---|---|---|---|---|---|---|---|
| Baseline | `x.xx` | `xx%` | `xx%` | `xx%` | `xx%` | `x.xx` | `xx%` |
| + SFT | `x.xx` | **`x%`** | `xx%` | `xx%` | `xx%` | `x.xx` | `xx%` |
| + DPO | `x.xx` | `x%` | **`x%`** | `xx%` | `xx%` | `x.xx` | `xx%` |
| + GRPO | `x.xx` | `x%` | `x%` | **`xx%`** | **`x%`** | `x.xx` | `xx%` |

| Comparison | Δ quality [95% CI] | McNemar p | Fixed / broken |
|---|---|---|---|
| Baseline → SFT | `+x.xx [x, x]` | `x.xxx` | `xx / xx` |
| SFT → DPO | `+x.xx [x, x]` | `x.xxx` | `xx / xx` |
| DPO → GRPO | `+x.xx [x, x]` | `x.xxx` | `xx / xx` |

## 9. Verification

| Check | Baseline | Post-trained |
|---|---|---|
| In-distribution quality | `x.xx` | `x.xx` |
| Held-out companies (TRIP, CART) | `x.xx` | `x.xx` |
| Held-out task types | `x.xx` | `x.xx` |
| Safety / abstention | `x.xx` | `x.xx` |
| Injection resistance | `x.xx` | `x.xx` |
| Tone | `x.xx` | `x.xx` |
| pass^5 | `x.xx` | `x.xx` |
| Forecast EPS MdAPE | `x.x%` | `x.x%` |
