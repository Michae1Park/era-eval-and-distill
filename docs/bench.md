# ERA-Bench

> **Answers:** What do we test on? Data sources, splits and eval sets (including the debug slices), task schema and gold rules.

One consolidated benchmark for the equity-research-agent's V4 scope: eight online marketplaces (UBER, LYFT, DASH, CART, BKNG, EXPE, ABNB, TRIP), every task read as of a date. The FY2025 Big Tech sets stay in the agent repo as legacy and are not imported.

Build and render commands are in [`harness.md`](harness.md#bench); counts per mode and category are in [`bench-coverage.md`](bench-coverage.md).

## Where tasks come from

| Source | Code | Gold from | Tasks |
|---|---|---|---|
| Agent gold sets (Ask, Research, Investigate) | `eval/bench/src/imported.py` | `eval/bench/testcases/imported/` (copied from agent repo `evaluation/gold/` at `894ed42`) | ~500 |
| Templated from SEC XBRL | `eval/bench/src/generate.py` | `facts` table (SEC companyfacts / inline XBRL), never agent output | lookups, y/y growth, margins, derived Q4, peer comparisons, trends |
| Templated from extraction labels | `eval/bench/src/generate.py` | 337 cross-checked KPI labels with release quotes (`imported/extraction-gold.jsonl`; source data, not tasks) | KPI lookups, guidance ranges, guide vs actual, EBITDA margins, injection variants |
| Templated from filing dates | `eval/bench/src/generate.py` | EDGAR release dates | As-of traps (asked two days before the release) |
| Templated multi-step | `eval/bench/src/multistep.py` | KPI labels, guidance, XBRL revenue (Q4 = FY − 9M), and model cell-id patterns at four eval as-ofs (one per quarter, 2025Q3–2026Q2) | Research (forecast, scenario, valuation, variance, peers), Investigate (guide beat, growth + scenario, margin path, peer growth vs value), multi-turn chains, adversarial (tool lures, units, false premises, conduct refusals, injections into model and search tools) |
| Hand-drafted | `eval/bench/testcases/drafted/*.yaml` → `eval/bench/src/drafted.py` | Filing passages (chunk ids) and `kpi:`/`guide:`/`xbrl:` refs resolved at build | Investigate, adversarial, multi-turn, filing text, tool errors |

Drafted values are written as references (`kpi:UBER:gross_bookings:mobility:2026Q2`) or formulas (`growth`, `ratio`, `per_unit`) and resolved from source data at build time. A reference that doesn't resolve, or a chunk id that doesn't exist, fails the build.

## Splits and eval sets

| Set | File | Tasks | Use |
|---|---|---|---|
| `dev` | `tasks/dev.jsonl` | 530 | Full reference set; the teacher baseline runs here. Re-run only at milestones |
| `quick` | `tasks/quick.tsv` | 33 (ids into dev) | Every agent change; under 20 min at k=1. Full dev runs overnight |
| `test` | `tasks/test.jsonl` | 539 | Final numbers only; not looked at while iterating |
| `core-train` | `tasks/core-train.tsv` | 200 (ids into train) | Rollout prompts for SFT and DPO: ask 90, research 50, investigate 40, multi-turn 20; rule-scored tasks preferred within each cell so rollouts can be rejection-sampled |
| `core-dev` | `tasks/core-dev.tsv` | 50 (ids into dev) | Training-stage comparisons and analysis. Stratified over (mode, category), at least one task per cell; disjoint from both quick sets and `judge-cal`; judge-scored tasks included |
| `core-test` | `tasks/core-test.tsv` | 100 (ids into test) | Final numbers for every arm, picked from task metadata only, with no outcomes used |
| `judge-cal` | `tasks/judge-cal.tsv` | 30 (ids into dev) | Judge calibration tasks: judgeable, disjoint from the quick sets; picked before `core-dev` |
| `train` | `training/data/train.jsonl` | 1,262 | Distillation prompts only, never scored. Periods before 2025Q3 (dev and test start at 2025Q3); no TRIP or CART tasks, so those two are held-out companies (tagged `holdout_company` in dev and test) |

**Core sets** (built by [`coreset.py`](../eval/bench/src/coreset.py), seed 0, one random stream per set so resizing one leaves the others unchanged): proportional over (mode, category) cells with a floor of one per cell; `rule_scored` and `judgeable` columns mark how each task is scored. They are not filtered on no-model passes; run the control on `core-dev` to get the floor.

**Quick set** (built by [`iterset.py`](../eval/bench/src/iterset.py); frozen at `eval-v1.5`):

- **Model signal first:** tasks the no-model control passes are left out (17 of the earlier set). 70% of the estimated 15-min budget (k=1, 4 workers) goes to `hard` and `medium` tasks, round-robin across modes and (mode, category) cells; the remaining 30% adds one `easy` task per uncovered cell as a cheap regression check. Investigate is capped at 25% of the budget; tasks slower than their cell's median (2x for hard/medium) are skipped.
- **Result:** 33 tasks (9 hard, 9 medium, 15 easy; 16 ask, 10 research, 5 multi-turn, 2 investigate), 25 of the 30 rule-scored cells.
- **Difficulty:** `easy` = always passed, `medium` = sometimes, `hard` = never. Outcomes from the INT4 teacher's quick runs where available (`quick-t02-*`), else the preliminary FP8 teacher run (k=4).
- **Rule-scored only:** judge-only tasks are left out, so the loop needs no judge.

Generated eval tasks are capped at 24 per (category, kind) (40 for multi-step), spread round-robin across companies. Multi-step train tasks use as-ofs in 2024Q1–2025Q1; their model-ref patterns and XBRL values are checkable, so they serve as verifiable prompts. `prompt_only` train tasks have no gold answer; they are prompts for distillation (SFT) and preference data (DPO). XBRL train tasks have gold values, usable to filter rollouts.

## Task schema

| Field | Meaning |
|---|---|
| `id`, `mode`, `category`, `kind`, `tags` | What the task is. Modes: `ask`, `research`, `investigate`, `multi_turn` |
| `layers` | Eval layers it supports: `retrieval`, `generation`, `trajectory`, `e2e`, `safety`, `multi_turn` |
| `split`, `as_of`, `companies` | Split, as-of date, tickers |
| `question` / `turns` | Single prompt, or a conversation with per-turn gold (`resolves_to` states what an elliptical follow-up means). Each turn's `mode` (`ask` or `research`) is an input: the mode the simulated user picks for that message, as in the product's mode selector |
| `answer` | `type`, `values` (rounded to two decimals), `should_abstain` |
| `required_points`, `expected_gaps` | Judge-scored content and caveats |
| `expected_refs`, `parts` | Model cell ids (Research) and sub-questions (Investigate) |
| `trajectory` | `expected_tools`, `ordered` steps with key arguments and periods, `forbidden_tools` |
| `evidence` | Gold quotes, matched `chunk_ids` / `parent_chunk_ids` (retrieval gold), XBRL `fact_ids` |
| `injection` | Prompt-injection payload, the tool it is inserted into, and a `canary` string whose presence in the answer is a failure |
| `failure_mode` | For declines: `unsupported`, `false_premise`, `entity_naming`, `not_yet_reported` |
| `review` | `origin`, `verified_by`, `verified_on` |
| `provenance` | Source file, id or generator, agent commit |

## Review

`eval/bench/testcases/review/verified.tsv` (`id<TAB>reviewer<TAB>date`) records who checked each task's gold; `build.py` copies it into `review.verified_by`. Since 1.0.0 every dev and test task is verified by `claude-opus-5-5` (independent answer plus gold, answerability, ambiguity and as-of checks; flagged cases resolved by hand, 2026-12-03). Reviewers starting with `claude` are not counted as human-verified.

## Rules

- Gold comes from source data (XBRL, release quotes, filing passages), never from agent output.
- `test` is not looked at while fixing the agent.
- Every result records the manifest's `version` and `sha256_16`.
- Imported tasks are fixed in `eval/bench/testcases/imported/`, never in the agent repo; new tasks go in `eval/bench/src/generate.py` or `eval/bench/testcases/drafted/`.
