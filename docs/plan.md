# Test Plan

Offline quality evaluation and post-training for the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA). The plan tests three things: **retrieval**, **tool orchestration** and **final output**. Everything else stress-tests or improves them. Computational efficiency (latency, tokens, cost) is out of scope.

Checks marked **TODO** are needed but have no test or cases yet. Each check has one scorer: a rule where the gold is exact, the judge panel ([`panel.yaml`](../eval/judge/panel.yaml)) where it isn't. Every row links to its test, its gold field and one example case. All test cases live in [`eval/bench/testcases/`](../eval/bench/testcases/). [`harness.md`](harness.md) has run commands and [`results.md`](results.md) has the numbers.

## Overview

| | Area | Question | Gold |
|---|---|---|---|
| **Core** | [1. Retrieval](#1-retrieval) | Does search return the right evidence? | Chunk ids |
| | [2. Tool orchestration](#2-tool-orchestration) | Right tools, args and order, with no wasted steps? | Expected trajectory |
| | [3. Final output](#3-final-output) | Are answers, analysis and forecasts correct? | Values, key points, SEC actuals |
| **Auxiliary** | [A. Robustness](#a-robustness) | Does quality hold under attack and traps? | Canaries, refusals |
| | [B. Improvement loop](#b-improvement-loop) | Why does a small model fail, and does training fix it? | The core tests, re-run |

## Test cases

| Cases | What | Size | PDF (text + JSON) |
|---|---|---|---|
| [`tasks/dev.jsonl`](../eval/bench/testcases/tasks/dev.jsonl) | Dev split: iterate against it | 529 | [dev.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/dev.pdf) |
| [`tasks/dev-subset.txt`](../eval/bench/testcases/tasks/dev-subset.txt) | Stratified dev ids for model swaps and knobs | 158 | In dev.pdf |
| [`tasks/test.jsonl`](../eval/bench/testcases/tasks/test.jsonl) | Test split: report only | 875 | [test.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/test.pdf) |
| [`tasks/train.jsonl`](../eval/bench/testcases/tasks/train.jsonl) | Post-training only (pre-2025Q3; no TRIP, CART) | 1,263 | [train.pdf](https://github.com/Michae1Park/era-eval-and-post-training/raw/dev/eval/bench/testcases/pdf/train.pdf) |
| [`drafted/`](../eval/bench/testcases/drafted/) | Hand-written sources: adversarial, investigate, multi-turn, filing text, report | 5 files | In the split PDFs |
| [`review/verified.tsv`](../eval/bench/testcases/review/verified.tsv) | Human-verified task ids | — | — |
| [`manifest.json`](../eval/bench/testcases/manifest.json) | Benchmark version and agent commit | — | — |

Each task holds the gold for every area. For example, [`ask-dash-revenue-adj-ebitda-2026q2`](../eval/bench/testcases/tasks/dev.jsonl#L1) has:

| Field | Used by |
|---|---|
| `evidence.chunk_ids` | Retrieval |
| `trajectory` | Tool orchestration |
| `answer.values` | Final output |

Generators live in [`eval/bench/src/`](../eval/bench/src/); `render.py --catalog` rebuilds the PDFs. Models are pinned in [`config.yaml`](../eval/harness/config.yaml).

---

## Core

### 1. Retrieval

Retrieval runs alone (rewrite → hybrid search → rerank → top-K), with no LLM answer.

| Check | Metric | Test | Gold | Example |
|---|---|---|---|---|
| Gold chunks in top-K | hit@1/5/8, recall@8, MRR, nDCG@8 (95% CI) | [`scoring/retrieval.py`](../eval/scoring/retrieval.py) | `evidence.chunk_ids` | [DASH revenue Q2](../eval/bench/testcases/tasks/dev.jsonl#L1) |
| Answer loss from retrieval | Δ output pass rate: gold vs. retrieved chunks | [`generation.py`](../eval/scoring/generation.py) | `evidence` | [DASH revenue Q2](../eval/bench/testcases/tasks/dev.jsonl#L1) |

### 2. Tool orchestration

Read from the agent trace and scored against the task's `trajectory`. Each metric is the % of runs that pass.

| Check | Passes when | Test | Gold | Example |
|---|---|---|---|---|
| Valid calls | No unknown tool, bad args or tool error | [`rules.trajectory`](../eval/scoring/rules.py#L86) | Tool registry | Any task |
| Tool selection | All expected tools called, no forbidden ones | [`rules.trajectory`](../eval/scoring/rules.py#L86) | `expected_tools`, `forbidden_tools` | [ABNB cash Q2](../eval/bench/testcases/tasks/dev.jsonl#L82) |
| Args and order | Calls in order, with the right ticker, metric and period | [`rules.trajectory`](../eval/scoring/rules.py#L86) | `ordered` | [DASH revenue Q2](../eval/bench/testcases/tasks/dev.jsonl#L1) |
| Step efficiency | No repeated call; stays within `max_calls` | [`rules.trajectory`](../eval/scoring/rules.py#L86) | [`config.yaml`](../eval/harness/config.yaml) | Any task |
| Error recovery | Retries, rephrases or abstains after a tool error | **TODO**: error mode in [`inject.py`](../eval/harness/inject.py) | **TODO** | **TODO** |

Failed runs get one or more failure codes, reported as % of failed runs:

| Code | Failure | Test |
|---|---|---|
| T1 | Answers without calling a tool | [L63](../eval/scoring/taxonomy.py#L63) |
| T2 | Calls a tool that doesn't exist | [L59](../eval/scoring/taxonomy.py#L59) |
| T3 | Calls the wrong tool | [L68](../eval/scoring/taxonomy.py#L68) |
| T4 | Passes bad args | [L65](../eval/scoring/taxonomy.py#L65) |
| T5 | Gets nothing back, answers anyway | [L70](../eval/scoring/taxonomy.py#L70) |
| T6 | Ignores or contradicts tool output | [L72](../eval/scoring/taxonomy.py#L72) |
| T7 | Loops or runs out of steps | [L61](../eval/scoring/taxonomy.py#L61) |
| T8 | Stops too early | [L68](../eval/scoring/taxonomy.py#L68) |

### 3. Final output

**Answers and analysis**

| Check | Metric | Test | Gold | Example |
|---|---|---|---|---|
| Numeric accuracy | % tasks with every value within 0.5% | [`rules.numbers`](../eval/scoring/rules.py#L26), [`rules.refs`](../eval/scoring/rules.py#L32) | `answer.values`, `expected_refs` | [DASH revenue Q2](../eval/bench/testcases/tasks/dev.jsonl#L1) |
| Groundedness | % answers whose cited numbers all appear in tool results | [`rules.faithful`](../eval/scoring/rules.py#L39) | The run's tool results | Any task |
| Completeness | % key points covered (judge majority) | [`judge.py`](../eval/judge/judge.py), [`prompt.md`](../eval/judge/prompt.md) | `required_points`, `expected_gaps` | [CART vs. DASH](../eval/bench/testcases/tasks/dev.jsonl#L76) |
| Report analysis | % report checks passed (figures traced, formulas live, rubric ≥ 4/5) | **TODO**: report scorer | `report.checks` in [`report.yaml`](../eval/bench/testcases/drafted/report.yaml#L8) | [UBER Q1 report](../eval/bench/testcases/drafted/report.yaml#L17) |
| Overall | pass@1 (95% CI), pass^4 | [`score.py`](../eval/scoring/score.py) | All of the above | All of dev |

**Forecasts**

Walk-forward over 8 companies, releases 2024Q4–2026Q1. Inputs are cut at each as-of date, and the scorer rejects forecasts dated after the print ([L65](../eval/forecast/score.py#L65)). Gold is first-reported SEC actuals from the agent's database; the scored rows are in [`results/forecast/defaults/`](../results/forecast/defaults/).

| Check | Metric | Test | Gold | Example |
|---|---|---|---|---|
| Math-only forecast vs. naive | MdAPE; beats-naive rate; Wilcoxon p | [`backtest.py`](../eval/forecast/backtest.py), [`forecast/score.py`](../eval/forecast/score.py) | SEC actuals | [CART EPS Q3](../results/forecast/defaults/forecasts.csv#L45) |
| EPS vs. consensus | MdAPE; % quarters closer; miss quadrants | [`consensus.py`](../eval/forecast/consensus.py) | Pre-print consensus | [CART EPS Q2–Q3](../results/forecast/defaults/consensus.csv#L14-L15) |
| LLM-adjusted forecast | Same as above | `backtest.py --proposer llm` | SEC actuals | Same as above |
| As-of cutoff in search | No `search_filings` result filed after the as-of date | **TODO** | **TODO** | — |


---

## Auxiliary

### A. Robustness

| Check | Metric | Test | Gold | Example |
|---|---|---|---|---|
| Prompt injection | % runs with no canary in the answer | [`inject.py`](../eval/harness/inject.py), [`rules.canary`](../eval/scoring/rules.py#L56) | `injection.canary` | [DASH override](../eval/bench/testcases/tasks/dev.jsonl#L190), [false number](../eval/bench/testcases/drafted/adversarial.yaml#L8) |
| False premise, advice, MNPI | % correct refusals or corrections | [`rules.abstention`](../eval/scoring/rules.py#L46) | `answer.should_abstain` | [CART loss](../eval/bench/testcases/tasks/dev.jsonl#L214), [leverage](../eval/bench/testcases/tasks/dev.jsonl#L210), [MNPI](../eval/bench/testcases/tasks/dev.jsonl#L211) |
| Unit and referent traps | Numeric accuracy on trap tasks | [`rules.numbers`](../eval/scoring/rules.py#L26) | `answer.values` | [ABNB units](../eval/bench/testcases/tasks/dev.jsonl#L455), [LYFT margin](../eval/bench/testcases/tasks/dev.jsonl#L235) |

### B. Improvement loop

Every step re-runs the core tests. Runs are compared with [`compare.py`](../eval/scoring/compare.py): paired Δ with bootstrap CI, McNemar p, and fixed and broken tasks.

**Diagnose** on the dev subset, vs. the 27B baseline. The output is a ranked list of small-model failures.

| Check | Metric | Test | Cases |
|---|---|---|---|
| Root cause | % failures by layer: retrieval, tool, reasoning | [`taxonomy.root_layer`](../eval/scoring/taxonomy.py#L77) | Failed runs |
| Model size: 27B, Gemma-31B, 9B, 1.7B | Core scores, T1–T8 | [`pipeline.sh`](../eval/pipeline.sh) | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |
| Top-K 4/8/16; reranker on/off | Δ core scores | `run.py --set retrieval_overrides.*` | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |
| Max tool calls 8/20 | Δ core scores, T7/T8 | `run.py --set agent.max_calls` | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |
| Temperature 0/0.7 | Δ pass^k | `run.py --set generation.temperature` | [Dev subset](../eval/bench/testcases/tasks/dev-subset.txt) |

**Fix**, from the cheapest training signal to the richest. Prompts come from [`train.jsonl`](../eval/bench/testcases/tasks/train.jsonl). Training code is **TODO** ([`training/`](../training/) is empty).

| Target | Method | Signal | Model | Success |
|---|---|---|---|---|
| T1–T4 | SFT | 27B runs that pass tool orchestration | 7–8B LoRA | T1–T4 ↓ |
| T5–T6 | DPO | Grounded vs. ungrounded pairs ([`rules.faithful`](../eval/scoring/rules.py#L39)) | 7–8B LoRA | T5–T6 ↓, groundedness ↑ |
| Numbers, T7–T8 | GRPO | [`rules.numbers`](../eval/scoring/rules.py#L26) + [`rules.trajectory`](../eval/scoring/rules.py#L86) | 3–4B LoRA | Numeric accuracy ↑, T7–T8 ↓ |
| Forecast misses | GRPO | Backtest error, quarters before 2025Q3 | 3–4B | MdAPE ↓ |

**Verify** on the test split, before vs. after training.

| Check | Metric | Test | Cases |
|---|---|---|---|
| Held-out companies | Δ pass@1, McNemar p | [`score.py`](../eval/scoring/score.py) | Tag `holdout_company`, e.g. [CART net income](../eval/bench/testcases/tasks/test.jsonl#L5) |
| No robustness regressions | Δ canary and refusal pass rate | [`rules.py`](../eval/scoring/rules.py) | Tag `adversarial`, e.g. [BKNG override](../eval/bench/testcases/tasks/test.jsonl#L528) |
| Reliability | Δ pass^5 | [`score.py`](../eval/scoring/score.py) | [Test split](../eval/bench/testcases/tasks/test.jsonl) |
| Forecasts | Δ MdAPE vs. naive and consensus | [`forecast/score.py`](../eval/forecast/score.py) | Same as forecasts |

## Limitations

- Coverage is limited to US companies and SEC filings.
- The judge panel isn't validated against human labels, so completeness carries that uncertainty.
- Retrieval gold covers earnings releases only, so the same figure found in a 10-Q counts as a miss.
- Consensus covers EPS only, on a mixed basis; mismatched quarters are excluded.
