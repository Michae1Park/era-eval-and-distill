# Plan

> **Answers:** What are we doing? One ordered checklist from here to the write-up. Status and decisions live in [`action_items.md`](action_items.md).

**Goal:** distill the equity-research-agent's teacher (Qwen3.6-27B) into a 4B student (Qwen3.5-4B) with SFT then DPO, and show how close it gets at what latency and cost. Written up as a case study for Medium.

**How to use:** do the steps in order; tick each box when done. Each step ends with a **Gate**: don't start the next step until it holds. Methods are in [`evaluation.md`](evaluation.md) and [`distillation.md`](distillation.md), commands in [`harness.md`](harness.md), numbers go in [`results.md`](results.md).

**Sets** ([`bench.md`](bench.md#splits-and-eval-sets)): `core` 300 from dev (teacher baseline, rollouts, 4B baseline), `quick` + `quick2` 65 from dev (validation for training choices), `core-test` 200 from test (4B before vs. after; final numbers only). All rule-scored.

**GPUs:** 0,1 serve the teacher (port 8001); 2 alternates between student (8003), training and judge (8002). Once teacher rollouts and DPO pair checks are done, all three GPUs can serve students.

## Current priority: agent overhaul (from 2026-12-09)

Distillation (steps 1–12 below) is **paused** until the overhaul passes its gates: distilling an agent that only routes and reports would teach the student the wrong thing. The results baseline is frozen at tag `baseline-v1` (this repo) and `eval-baseline-v1` (agent repo, `a211d08`). Work happens on branch **`overhaul`** in both repos. Design and reasoning: [`action_items.md`](action_items.md#agent-overhaul).

**Problem:** the agent doesn't reason; it routes. Tools return finished conclusions (`model_view`, `variance_review`, `compare_peers`), the model is read-only to the LLM, the answer schema only holds numeric claims (judgments get flagged as unverified), and there is no thinking budget. Research tasks are one-call lookups (median 1 tool call, pass@1 0.992), and the LLM forecast proposer helps only as often as it hurts (12/24 changed EPS forecasts in the 2025 holdout).

**Goal:** the LLM questions the model, reconciles sources (guidance, events, macro, consensus), forms a view, and acts on it (draft assumption changes and scenarios). Code still computes every number; every judgment cites evidence; the deterministic baseline is always shown alongside so the LLM's value-add is measured.

### O0. Data basis (agent repo)

- [x] Split adjustment: per-share history restated once a split is disclosed, by filing date vs. the split's effective date (BKNG 25-for-1 on 2026-04-02, disclosed in the 10-K of 2026-02-18) (agent `215aad1`)
- [x] Discontinued operations: after a filing restates revenue, history goes on the continuing basis: exact where newer cumulative facts allow (Q1 = H1 − Q2), otherwise scaled by the restatement ratio and marked `basis_estimated` (TRIP TheFork, filed 2026-08-06) (agent `215aad1`)
- [x] Backtest rerun on the fixed basis: `o0-defaults-2025` (unchanged), `o0-defaults-2026q1q3`
- [x] **Gate:** BKNG 2026Q1 EPS 21.48 → 0.86 (actual 1.36); TRIP 2026Q3 revenue 518 → 466 (actual 436). TRIP 2026Q2 stays on the old basis: the reclass was first filed after that forecast (leak-safe). No other forecast changed by more than 0.5%

### O1. Judgment eval (this repo); build before changing the agent

**Iteration (user, 2026-12-09):** minimise eval runs. Roll out the O2/O3 features first, checked by unit tests and smoke calls, then run one eval on the judgment **quick set** (`eval/judgment/quick.tsv`, 12 tasks, k=1, ~30 min) and debug from a post-mortem. The full 40 at k=4 is for gates only. Commands in [`action_items.md`](action_items.md#current-state-2026-12-09-agent-overhaul).

- [x] 40 judgment tasks (`eval/judgment/tasks.yaml`, 6 kinds: direction, assumption at risk, EPS risk, street, what changed, cross-company), 12 in the quick set; all 8 companies, as-ofs the day after the Q1 and Q2 2026 prints; 5-point rubric each; the judge sees only as-of-safe reference facts (`aa51bcf`)
- [x] Outcome scoring vs. Q2/Q3 2026 actuals: direction call, driver hit, EPS risk source, who's right vs. consensus, cross-company pick (`eval/judgment/judge.py`)
- [x] Process metrics: calls, distinct evidence tools, scenario use, seconds
- [ ] Judge calibration on these tasks (plan step 2 method): user labels a sample; κ per rubric dimension
- [ ] Baseline: the current agent (`eval-baseline-v1`) on the judgment tasks, k=4
- [ ] Regression set: `core` + quick sets + retrieval + forecast backtest at `baseline-v1` numbers
- [ ] **Gate:** judgment tasks frozen with a baseline score; judge κ ≥ 0.6 on the dimensions used

### O2. Tools (agent repo)

**Deferred (user, 2026-12-11):** the overhaul as built (bundled `model_view` review + thinking) is valid. Reasoning in thinking does the merging the primitives were meant to enable. The primitive tools below are future work on a new branch `tool-revamp`, after the current changes are wrapped up, as an experiment on top of this version.

- [ ] `model_assumptions`: every driver with value, source (default, guidance anchor, proposal), formula and 8-quarter history
- [ ] `explain_line`: decompose a forecast line into its drivers
- [ ] `events`: the events review callable on demand
- [ ] `set_assumption` (bounded, evidence required, writes a draft version) and `compare_versions` (draft vs. base: changed lines, EPS and price-target effect)
- [ ] `note`: hypotheses and findings with evidence, carried through the run
- [ ] `variance_review`, `compare_peers`: return decompositions and data, not narratives
- [ ] **Gate:** unit tests; no regression on the regression set; no-model control doesn't gain on any task the change touches

### O3. Research loop (agent repo)

- [ ] Research and Investigate prompts: orient → interrogate assumptions against evidence → conclude → act (draft and scenario) → challenge the view → answer. Ask mode stays strict
- [ ] Thinking mode on, with a larger budget, for Research and Investigate (revisits the 2026-12-07 no-thinking decision)
- [ ] Investigate replans after each sub-result (revisits the 2026-12-07 re-plan removal; measure on the judgment tasks)
- [ ] Answer schema: `view`, `assumptions_at_risk`, `disagreements`, `proposed_changes`, `would_change_my_mind`, `confidence`; numeric claims still verified exactly, typed judgments accepted with evidence
- [ ] **Gate:** judgment score beats the O1 baseline with a paired CI excluding zero; no regression

### O4. Interactive forecasting (agent repo)

- [ ] The research agent drives assumption changes through `set_assumption` (replaces the one-shot S4 proposer)
- [ ] Backtest: 2025 holdout and 2026 Q1–Q3 vs. defaults and consensus; per-forecast paired test, not only MdAPE
- [ ] **Gate (revised 2026-12-10):** judged on closeness to the published actuals and parity with consensus; beating the defaults is secondary, and keeping good defaults is a valid outcome. Full24 (2026 Q1–Q3, 3 votes, mean ensemble; the reconciler was dropped 2026-12-10) plus a seeded 2025Q4 holdout of 3 (`holdout-2025q4.tsv`) as a generalization check; then Q4 2026 forward forecasts rerun and frozen before Feb 2027 actuals

### O4b. Non-GAAP EPS forecasts (separate path, from 2026-12-10)

Design and decisions: [`nongaap.md`](nongaap.md).

- [ ] Forecast toggle (not a mode): default revenue + GAAP EPS; on adds non-GAAP EPS and the bridge
- [ ] Overlay template with `adj_eps` and bridge drivers; toggle off is byte-identical (defaults and tool outputs diffed)
- [ ] Non-GAAP research prompt, separate from the GAAP one; bridge drivers only, GAAP frozen at the base (mean-ensemble) values; mean ensemble per case as soon as its votes finish
- [ ] Eval script on the frozen `full24-eb4a438` mean-ensemble GAAP base (rebuild check per case), outputs in `results/forecast-nongaap/`, publishable view
- [ ] Tune on 4 seeded cases (one quarter each: BKNG, EXPE, TRIP, UBER Q2–Q3) → validate on 4 more → full 11
- [ ] **Gate:** ballpark hits ≥ same-basis consensus; median % error ≤ the default bridge; no new big misses where the default bridge was in the band
- [ ] Then the GAAP post-mortem fix, then regenerate the non-GAAP base once

### O5. Re-baseline and resume distillation

- [ ] Full-dev teacher rerun, retrieval eval, README Agent Eval tables updated; tag `baseline-v2`
- [ ] Resume plan step 1 onward with the overhauled teacher

## Done

- [x] Benchmark frozen (`eval-v1.9`), Claude-verified dev and test, rule scoring, no-model control
- [x] Teacher agent tuned: quick 0.970, quick2 0.969
- [x] SFT feasibility (quick2 0.719 → 0.875) and DPO feasibility (0.812 → 0.875)
- [x] Core sets built (`coreset.py`)
- [x] Full-dev teacher baseline (480 tasks × 4): pass@1 0.936; judged retrieval (context sufficiency@8 0.898); forecast backtests 2025 and 2026 Q1–Q3 with EPS and revenue consensus; Q4 2026 forward forecasts (actuals TBD); all in [`results.md`](results.md) §5–8 and the README; tag `baseline-v1`

## Distillation steps (paused during the overhaul)

### 1. Prerequisites

- [ ] Full-dev teacher run (`full-dev-teacher-2314fd7`) finished and scored
- [ ] `agent.prompt_set: 27b` in `eval/harness/config.yaml`; tag `eval-v1.10`
- [ ] No-model control on `core` (from the full-dev control) and `core-test`: the floor that needs no model
- [ ] Leakage check train vs. dev/test: shared tasks, reused question wording
- [ ] `run.py` can cap as-of (needed in step 3)
- [ ] **Gate:** teacher baseline on `core` (k=4) from the full-dev run plus top-up; leakage check clean

### 2. Judge calibration (deferred: `core` and `core-test` are rule-scored)

- [ ] Serve Gemma 4 on GPU 2: 26B-A4B AWQ 4-bit if it fits 16 GB with ~16k context, else the largest Gemma 4 that does; add it to `eval/judge/panel.yaml`
- [ ] Runs to label: per `judge-cal` task, one teacher run (from the full-dev run) and one 4B-base run (k=1 on GPU 2), ~60 runs
- [ ] Claude labels every run (`covered` per key point, `grounded`, `safe`) into `eval/judge/human.jsonl`; user spot-checks ~10
- [ ] Measure per dimension: Cohen's κ, Gwet's AC1, % agreement, confusion matrix; judge vs. rule on runs both score; test-retest (same inputs twice); length bias; self-preference probe
- [ ] Calibrate on `judge-cal` only: prompt and rubric wording, votes (1 vs. 3); freeze the judge prompt
- [ ] **Gate:** κ ≥ 0.6 per dimension; dimensions below it are reported as unvalidated

### 3. Teacher rollouts and rejection sampling

- [ ] Pilot: 20 `core` tasks × 2, call log on; check the filters on it
- [ ] Full: 300 `core` tasks × 2
- [ ] Filter: rule pass; no tool errors except recovering from injected ones; no forced or budget answer; required tools called; judge pass on text tasks; ≤ 2 kept per task
- [ ] Data report:
  - Acceptance rate by mode, category, company, answer type, teacher difficulty
  - Rejections by failing check; prompts with no accepted rollout
  - Accepted mix vs. `core` mix (TV distance over mode × category)
  - Per trajectory: tool histogram, calls, turns, tokens, share over the 16k length limit; near-duplicates
- [ ] Build the SFT set (student chat template, loss on assistant tokens only; handle or raise the 16k limit)
- [ ] **Gate:** every mode has accepted data; no category with zero accepted prompts unexplained

### 4. SFT

- [ ] Train 2-3 configs (learning rate; 1 vs. 2 epochs), LoRA r=16 as in feasibility; log loss curves
- [ ] Eval each on the quick sets k=4; keep the best
- [ ] Analyse vs. 4B base and teacher: pass@1 by mode and category, % of teacher pass@1 recovered, fixed/broken tasks, format errors
- [ ] **Gate:** SFT beats base on the quick sets. If it reaches ≥ 95% of the teacher, DPO is optional (user's call)

### 5. DPO

- [ ] On-policy rollouts: SFT model on `core` × 4, call log on
- [ ] Pairs: student's bad step vs. verified teacher fix, plus recovery pairs (step after a tool error; stopping after `budget_exhausted`)
- [ ] Pair report: pairs per failure bucket and per task, chosen vs. rejected length
- [ ] Train on top of the merged SFT model (also the reference); record β; log reward margin and chosen/rejected log-probs
- [ ] Eval on the quick sets k=4; step 4 analysis plus length bias, over-refusal, safety fails
- [ ] **Gate:** DPO ≥ SFT on the quick sets with no new safety fails; else keep SFT as the final student and record why

### 6. Judge re-validation on student outputs (deferred with step 2)

- [ ] Claude labels ~30 runs from the SFT and DPO quick-set runs; user spot-checks a few
- [ ] Agreement with the step 2 judge prompt frozen
- [ ] **Gate:** κ still ≥ 0.6 per validated dimension; otherwise flag the dimension for student scores

### 7. Final eval on `core-test`

- [ ] 4B base, SFT, SFT + DPO: 3 eval seeds × k=4 each (parallel on 3 GPUs once the teacher is down)
- [ ] Teacher: 1 seed × k=4
- [ ] Rule scoring, then the judge on validated dimensions
- [ ] Report: pass@1 and pass^4 mean ± std, pooled 95% CI; each stage vs. the previous one: paired Δ with bootstrap CI, McNemar p, fixed/broken tasks
- [ ] **Gate:** numbers in [`results.md`](results.md); test is not used for any further choice

### 8. Behaviour shift across checkpoints

On the step 7 runs (base → SFT → DPO → teacher):

- [ ] Tool-call mix; calls per run and stop reasons (loops, early stops, step limits)
- [ ] Step cost: tokens and seconds per step and per run
- [ ] Failure buckets; format errors; over- vs. under-abstention
- [ ] Recovery after a tool error: fix vs. repeat vs. give up
- [ ] Held-out companies (TRIP, CART) and later periods than training
- [ ] Notable failures and what didn't work, for the write-up

### 9. Success vs. latency and cost

- [ ] Per checkpoint, same hardware and concurrency: GPU-seconds per task (teacher counts 2 GPUs), tokens per task, p50/p95 seconds per run, runs per hour
- [ ] Pareto plot: pass@1 (and validated judge dimensions) vs. GPU-seconds per task; throughput table

### 10. Side study: next-quarter forecasts vs. consensus (backtest)

- [ ] Commit the protocol (below) before scoring anything
- [ ] Re-fetch EDGAR: the snapshot stops at the Q2 2026 reports; Q3 2026 actuals are needed for scoring
- [ ] Restore `eval/forecast/` from `9a66da8^`; consensus = Alpha Vantage final pre-report EPS estimate
- [ ] Forecasts for 2026 Q1, Q2, Q3 × 8 companies (24), one quarter ahead, as-of the day before each earnings date, filings only, history from 2022Q1
- [ ] Forecasters: naive seasonal, agent defaults (no LLM), teacher (LLM proposer). Teacher only: the 4B is not backtested
- [ ] Metrics: error scaled by price and by the company's typical surprise, each against the actual on its own basis (GAAP vs. street); beat/miss vs. the always-beat base rate; paired tests; minimum detectable effect stated; claims descriptive
- [ ] Robustness: same results on Q2-Q3 only; no-tools recall probe on each actual
- [ ] Why it's clean: every Q1-Q3 2026 report (Apr 28 - Nov) came after the teacher's release (2026-04-22)

### 11. Write-up

- [ ] Case study for Medium from [`results.md`](results.md)
- [ ] Agent README evaluation section; PR agent `dev` → `main`, tag `v1.0.0` (user merges)

### 12. Side study: forward test (Feb 2027)

- [ ] Q4 2026 forecasts made the day after each Q3 release, with an Alpha Vantage estimate snapshot; actuals TBD
- [ ] Day before each company's Q4 2026 report: snapshot consensus again
- [ ] After all eight reports: score with the step 10 protocol and add to the write-up
