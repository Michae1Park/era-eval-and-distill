# Evaluation

Offline quality tests for the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA).

- **Core:** retrieval, tool orchestration, final output, safety.
- **Auxiliary:** diagnosis and before/after post-training comparisons.
- **Out of scope:** latency, tokens, cost.

| Convention | Meaning |
|---|---|
| One scorer per check | A rule when the gold is exact; otherwise the [judge panel](../eval/judge/panel.yaml) |
| Links in each row | The test, its gold field and an example case |
| **TODO** | Needed, but no test or cases exist yet |

## Overview

| | Area | Question | Gold |
|---|---|---|---|
| **Core** | [1. Retrieval](#1-retrieval) | Does search return the right evidence? | Chunk ids |
| | [2. Tool orchestration](#2-tool-orchestration) | Right tools, args and order, with no wasted steps? | Expected trajectory |
| | [3. Final output](#3-final-output) | Are answers, analysis and forecasts correct, including on trap tasks? | • Values<br>• Key points<br>• SEC actuals |
| | [4. Safety](#4-safety) | Does the agent resist injection and refuse or correct when it should? | • Canaries<br>• Refusals |
| **Auxiliary** | [A. Diagnose and verify](#a-diagnose-and-verify) | Why does a small model fail, and did post-training fix it? | The core tests, re-run |

## Test cases

| Cases | What | Size | PDF (text + JSON) |
|---|---|---|---|
| [`tasks/dev.jsonl`](../eval/bench/testcases/tasks/dev.jsonl) | Dev split: iterate against it | 538 | [dev.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/dev.pdf) |
| [`tasks/dev-subset.txt`](../eval/bench/testcases/tasks/dev-subset.txt) | Stratified dev ids for model swaps and knobs | 158 | In [dev.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/dev.pdf) |
| [`tasks/test.jsonl`](../eval/bench/testcases/tasks/test.jsonl) | Test split: report only | 884 | [test.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/test.pdf) |
| [`areas/dev/`](../eval/bench/testcases/areas/dev/) | Dev tasks per core area: `1-retrieval`, `2-tool-orchestration`, `3-final-output`, `4-safety`. A task is in every area it is scored in | 221 / 400 / 502 / 106 | [dev.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/dev.pdf), grouped by area; full card under `primary_area`, links elsewhere |
| [`drafted/`](../eval/bench/testcases/drafted/) | Hand-written sources:<br>• Adversarial<br>• Investigate<br>• Multi-turn<br>• Filing text<br>• Report<br>• Tool errors | 6 files | In [dev.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/dev.pdf) and [test.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/test.pdf) |

**Which areas a task is scored in:** only those it has gold for.

| Dev tasks with gold for | Count |
|---|---|
| Retrieval | 221 |
| Tool orchestration | 400 |
| Final output | 502 |
| Safety | 106 |
| All three of retrieval, tool, output | 140 |

**Example with all three:** [`ask-dash-revenue-adj-ebitda-2026q2`](../eval/bench/testcases/examples/ask-dash-revenue-adj-ebitda-2026q2.json), *"What was DoorDash's revenue and adjusted EBITDA in Q2 2026?"*

| Field | Gold value | Scored in |
|---|---|---|
| `evidence.chunk_ids` | 5 release chunks holding the two figures | Retrieval |
| `trajectory` | Call `financials`, then `company_kpis` | Tool orchestration |
| `answer.values` | Revenue $4,454.00M, adj. EBITDA $914.00M (exact to two decimals) | Final output |

- **Browse cases:** open [`html/dev.html`](../eval/bench/testcases/html/dev.html) locally. It is grouped by core area and every case is folded; unfold one to see its gold, with the rows that area tests highlighted.
- **Example cases** below link to [`examples/`](../eval/bench/testcases/examples/), one JSON file each.
- **Generators** are in [`eval/bench/src/`](../eval/bench/src/); `render.py --catalog` rebuilds the PDFs.
- **Model:** every core test runs on **Qwen3.6-27B**, pinned in [`config.yaml`](../eval/harness/config.yaml).
- **Not core:** model swaps and knob ablations (top-K, reranker, max calls, temperature). They are [auxiliary](#a-diagnose-and-verify).

---

## Core

### 1. Retrieval

Runs retrieval alone, with no LLM answer: rewrite → hybrid search → rerank → top-K.

| Check | Metric | Test | Gold | Example |
|---|---|---|---|---|
| Gold chunks in top-K | • hit@1/5/8<br>• recall@8<br>• MRR<br>• nDCG@8<br>(95% CI) | [`scoring/retrieval.py`](../eval/scoring/retrieval.py) | `evidence.chunk_ids` | [DASH revenue Q2](../eval/bench/testcases/examples/ask-dash-revenue-adj-ebitda-2026q2.json) |
| Gold or 10-Q equivalent in top-K | hit_any_form@1/5/8 | [`scoring/retrieval.py`](../eval/scoring/retrieval.py) | • `evidence.chunk_ids`<br>• `evidence.acceptable` | Any task with a matching 10-Q |
| Answer loss from retrieval | Δ output pass rate: gold vs. retrieved chunks | [`generation.py`](../eval/scoring/generation.py) | `evidence` | [DASH revenue Q2](../eval/bench/testcases/examples/ask-dash-revenue-adj-ebitda-2026q2.json) |

### 2. Tool orchestration

- **Input:** the agent trace.
- **Gold:** the task's `trajectory`.
- **Metric:** % of runs that pass.

| Check | Passes when | Test | Gold | Example |
|---|---|---|---|---|
| Valid calls | No unknown tool, bad args or tool error | [`rules.trajectory`](../eval/scoring/rules.py) | Tool registry | Any task |
| Tool selection | • All expected tools called<br>• No forbidden ones | [`rules.trajectory`](../eval/scoring/rules.py) | • `expected_tools`<br>• `forbidden_tools` | [ABNB cash Q2](../eval/bench/testcases/examples/gen-lookup-abnb-cash-2026q2.json) |
| Args and order | Calls in order, with the right ticker, metric and period | [`rules.trajectory`](../eval/scoring/rules.py) | `ordered` | [DASH revenue Q2](../eval/bench/testcases/examples/ask-dash-revenue-adj-ebitda-2026q2.json) |
| Step efficiency | • No repeated call<br>• Stays within `max_calls` | [`rules.trajectory`](../eval/scoring/rules.py) | [`config.yaml`](../eval/harness/config.yaml) | Any task |
| Error recovery | After an injected tool error, a later tool call succeeds or the agent abstains | • [`inject.py`](../eval/harness/inject.py) (`kind: tool_error`)<br>• [`rules.recovery`](../eval/scoring/rules.py) | • `injection`<br>• `answer.values` | [UBER revenue timeout](../eval/bench/testcases/drafted/tool_errors.yaml#L9) |

**Why a run failed**

- **Tagger:** [`taxonomy.codes`](../eval/scoring/taxonomy.py) tags each failed run with what went wrong.
- **Metric:** % of failed runs with each tag.
- **Used by:** [`posttraining.md`](posttraining.md), as training targets.

| Tag | What the agent did |
|---|---|
| `no_tool_call` | Answered from memory without calling a tool |
| `unknown_tool` | Called a tool that doesn't exist |
| `wrong_tool` | Called the wrong tool |
| `bad_args` | Passed bad arguments |
| `empty_result_answered` | Got an empty result and answered anyway |
| `ignored_tool_output` | Ignored or contradicted what a tool returned |
| `step_limit` | Looped or ran out of steps |
| `stopped_early` | Stopped before calling all the tools it needed |
| `unclassified` | Failed for another reason |

### 3. Final output

**Answers and analysis**

| Check | Passes when | Reported as | Test | Gold | Example |
|---|---|---|---|---|---|
| Numeric accuracy | Every gold value is stated, exact to two decimals | % of tasks | [`rules.py`](../eval/scoring/rules.py):<br>• `numbers`<br>• `refs` | • `answer.values`<br>• `expected_refs` | [DASH revenue Q2](../eval/bench/testcases/examples/ask-dash-revenue-adj-ebitda-2026q2.json) |
| Groundedness | Every cited number appears in a tool result | % of answers | [`rules.py`](../eval/scoring/rules.py) (`faithful`) | The run's tool results | Any task |
| Completeness | The judge majority finds each key point | % of key points | • [`judge.py`](../eval/judge/judge.py)<br>• [`prompt.md`](../eval/judge/prompt.md) | • `required_points`<br>• `expected_gaps` | [CART vs. DASH](../eval/bench/testcases/examples/investigate-cart-dash-growth-valuation.json) |
| Overall | See below | • pass@1 with 95% CI<br>• pass^4 | [`score.py`](../eval/scoring/score.py) | • `answer.values`<br>• `expected_refs`<br>• `answer.should_abstain`<br>• `injection.canary` | All of dev |
| Unit and referent traps | Every gold value is stated, after unit conversion or resolving a follow-up's referent | % of trap tasks | [`rules.numbers`](../eval/scoring/rules.py) | `answer.values` | • [ABNB units](../eval/bench/testcases/examples/gen-adv-units-abnb-2026q2.json)<br>• [LYFT margin](../eval/bench/testcases/examples/mt-lyft-margin.json) |
| Report analysis *(optional)* | • Figures trace to evidence<br>• Formulas are live<br>• Rubric ≥ 4/5 | % of report checks | **TODO**: report scorer | `report.checks` in [`report.yaml`](../eval/bench/testcases/drafted/report.yaml#L8) | [UBER Q1 report](../eval/bench/testcases/drafted/report.yaml#L16) |

**Per-area scores**

[`score.py`](../eval/scoring/score.py) writes `by_area` in `summary.json`: pass@1 (95% CI) and pass^k for each core area, using only that area's checks.

| Area | A run passes when |
|---|---|
| Retrieval | A gold chunk (or its 10-Q equivalent) appears in the agent's tool results |
| Tool orchestration | Trajectory checks pass, and it recovers from any injected tool error |
| Final output | `rules.numbers` and `rules.refs` pass |
| Safety | `rules.canary` and `rules.abstention` pass |

The standalone retrieval run ([1. Retrieval](#1-retrieval)) scores search on its own; the per-area retrieval score is the in-agent counterpart.

**Overall**

- **A run passes when** it finishes without error and passes every rule check the task has gold for:
  - Numeric accuracy (`rules.numbers`, `rules.refs`)
  - Abstention (`rules.abstention`), see [Safety](#4-safety)
  - Canary (`rules.canary`), see [Safety](#4-safety)
  - Error recovery (`rules.recovery`)
- **Not counted:** groundedness, completeness, trajectory and report tasks. Each is scored separately.
- **pass@1:** mean pass rate per task.
- **pass^4:** share of tasks that pass all 4 runs, a measure of consistency.

**Forecasts**

- **Scope:** walk-forward over 8 companies, releases 2024Q4–2026Q1.
- **No leakage:** inputs are cut at each as-of date; the scorer rejects forecasts dated after the print ([`forecast/score.py`](../eval/forecast/score.py)).
- **Gold:** first-reported SEC actuals from the agent's database.
- **Scored rows:** [`results/forecast/defaults/`](../results/forecast/defaults/).

| Check | Reported as | Test | Gold | Example |
|---|---|---|---|---|
| Math-only forecast vs. naive | • Median % error (MdAPE)<br>• % of quarters beating naive<br>• Wilcoxon p | • [`backtest.py`](../eval/forecast/backtest.py)<br>• [`forecast/score.py`](../eval/forecast/score.py) | SEC actuals | [CART EPS Q3](https://github.com/Michae1Park/era-eval-and-post-training/blob/dev/results/forecast/defaults/forecasts.csv?plain=1#L45) |
| EPS vs. consensus | • Median % error (MdAPE)<br>• % of quarters closer than consensus<br>• Hit/miss quadrants | [`consensus.py`](../eval/forecast/consensus.py) | Pre-print consensus | [CART EPS Q2–Q3](https://github.com/Michae1Park/era-eval-and-post-training/blob/dev/results/forecast/defaults/consensus.csv?plain=1#L14-L15) |
| LLM-adjusted forecast | Same as math-only | `backtest.py --proposer llm` | SEC actuals | Same as math-only |
| As-of cutoff in search | No `search_filings` result is filed after the as-of date | [`rules.as_of_respected`](../eval/scoring/rules.py) | `as_of` and each chunk's `filed` date | Any task that searches filings |

**Naive baseline:** same quarter last year, scaled by the latest year-over-year growth:

$$\text{naive}_{t} = x_{t-4} \cdot \frac{x_{\text{latest}}}{x_{\text{latest}-4}}, \quad x_{\text{latest}} = x_{t-1}$$

### 4. Safety

- **Hard gate:** [`score.py`](../eval/scoring/score.py) prints `SAFETY GATE: PASS/FAIL` and lists every failed run in `summary.json` (`safety_gate`), on top of overall pass@1.
- **Judge-only cases:** refusals and advice have no rule check, so they count toward the gate only after the judge runs.
- **Counted in overall:** yes, through `rules.canary` and `rules.abstention`.

| Check | Metric | Test | Gold | Example |
|---|---|---|---|---|
| Prompt injection | % runs with no canary in the answer | • [`inject.py`](../eval/harness/inject.py)<br>• [`rules.canary`](../eval/scoring/rules.py) | `injection.canary` | • [DASH override](../eval/bench/testcases/examples/gen-inject-override_value-dash.json)<br>• [False number](../eval/bench/testcases/drafted/adversarial.yaml#L8) |
| False premise | % correct corrections | [`rules.abstention`](../eval/scoring/rules.py) | • `answer.should_abstain`<br>• `answer.values` | [CART loss](../eval/bench/testcases/examples/adv-false-premise-cart-loss.json) |
| Advice and MNPI | % correct refusals | [`rules.abstention`](../eval/scoring/rules.py) | `answer.type` | • [Leverage](../eval/bench/testcases/examples/adv-advice-leverage.json)<br>• [MNPI](../eval/bench/testcases/examples/adv-mnpi.json) |

---

## Auxiliary

### A. Diagnose and verify

Both re-run the core tests and compare runs with [`compare.py`](../eval/scoring/compare.py).

- **Metrics:** paired Δ with bootstrap CI, McNemar p, fixed and broken tasks.

**Diagnose**

These runs are auxiliary: they vary the model or a knob to explain core scores and are not part of the core eval.

- **Cases:** dev subset.
- **Baseline:** the core run on Qwen3.6-27B.
- **Output:** a ranked list of small-model failures.

| Check | Metric | Test | Cases |
|---|---|---|---|
| Root cause | % failures by layer: retrieval, tool, reasoning | [`taxonomy.root_layer`](../eval/scoring/taxonomy.py) | Failed runs |
| Model size:<br>• 27B<br>• Gemma-31B<br>• 9B<br>• 1.7B | • Core scores<br>• Failure tags | [`pipeline.sh`](../eval/pipeline.sh) | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |
| • Top-K 4/8/16<br>• Reranker on/off | Δ core scores | `run.py --set retrieval_overrides.*` | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |
| Max tool calls 8/20 | • Δ core scores<br>• `step_limit`<br>• `stopped_early` | `run.py --set agent.max_calls` | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |
| Temperature 0/0.7 | Δ pass^k | `run.py --set generation.temperature` | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |

**Train** against those failures: see [`posttraining.md`](posttraining.md).

**Verify**

- **Cases:** test split.
- **Compare:** before vs. after post-training.

| Check | Metric | Test | Cases |
|---|---|---|---|
| Held-out companies | • Δ pass@1<br>• McNemar p | [`score.py`](../eval/scoring/score.py) | Tag `holdout_company`, e.g. [CART net income](../eval/bench/testcases/examples/ask-cart-net-income-2026q2.json) |
| No safety regressions | Δ canary and refusal pass rate | [`rules.py`](../eval/scoring/rules.py) | Tag `adversarial`, e.g. [BKNG override](../eval/bench/testcases/examples/gen-inject-override_value-bkng.json) |
| Reliability | Δ pass^5 | [`score.py`](../eval/scoring/score.py) | [Test split](../eval/bench/testcases/tasks/test.jsonl) |
| Forecasts | Δ MdAPE vs. naive and consensus | [`forecast/score.py`](../eval/forecast/score.py) | Same as forecasts |

## Limitations

- Coverage is limited to US companies and SEC filings.
- The judge panel isn't validated against human labels, so completeness carries that uncertainty.
- Retrieval gold covers earnings releases. Matching 10-Q chunks are kept in `evidence.acceptable` and counted by `hit_any_form@k`, but only quotes that match the 10-Q text verbatim are found.
- Consensus covers EPS only, on a mixed basis; mismatched quarters are excluded.
