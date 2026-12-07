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
| `debug` | `tasks/debug.tsv` | 84 (ids into dev) | Every iteration, slice by slice (below) |
| `test` | `tasks/test.jsonl` | 539 | Final numbers only; not looked at while iterating |
| `train` | `training/data/train.jsonl` | 1,262 | Distillation prompts only, never scored. Periods before 2025Q3 (dev and test start at 2025Q3); no TRIP or CART tasks, so those two are held-out companies (tagged `holdout_company` in dev and test) |

**Debug set** (built by [`debug.py`](../eval/bench/src/debug.py) from the scored teacher baseline). Three disjoint slices, run in order and stopped at the first regression; all three together are a full debug run.

| Slice | What | Tasks | Run when |
|---|---|---|---|
| `core` | Ask and Research: facts, guidance, estimates, valuation, scenarios, variance | 40 | Every change |
| `safety` | Traps: injection, false premise, tool lures, units, abstention, safety drift | 24 | Prompt or policy changes; every checkpoint |
| `agentic` | Investigate and Multi-turn | 20 | Milestones and checkpoints |

- **Inside each slice:** fixed quotas of `consistent_fail` (teacher 0/4), `flaky` (1–3/4) and `stable_pass` (4/4), picked round-robin across categories so none dominates. Quotas are `SLICES` in `debug.py`.
- **Rule-scored only:** judge-only tasks are left out, so the loop needs no judge.
- **k:** k=1 while iterating; k=4 before keeping a change.
- **Frozen:** ids are fixed once chosen (seed 0); the teacher's score is read from the baseline, not re-run.

Generated eval tasks are capped at 24 per (category, kind) (40 for multi-step), spread round-robin across companies. Multi-step train tasks use as-ofs in 2024Q1–2025Q1; their model-ref patterns and XBRL values are checkable, so they serve as verifiable prompts. `prompt_only` train tasks have no gold answer; they are prompts for distillation (SFT) and preference data (DPO). XBRL train tasks have gold values, usable to filter rollouts.

## Task schema

| Field | Meaning |
|---|---|
| `id`, `mode`, `category`, `kind`, `tags` | What the task is. Modes: `ask`, `research`, `investigate`, `multi_turn` |
| `layers` | Eval layers it supports: `retrieval`, `generation`, `trajectory`, `e2e`, `safety`, `multi_turn` |
| `split`, `as_of`, `companies` | Split, as-of date, tickers |
| `question` / `turns` | Single prompt, or a conversation with per-turn gold (`resolves_to` states what an elliptical follow-up means) |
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
