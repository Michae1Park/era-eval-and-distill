# Plan

> **Answers:** What are we doing? One ordered checklist from here to the write-up. Status and decisions live in [`action_items.md`](action_items.md).

**Goal:** distill the equity-research-agent's teacher (Qwen3.6-27B) into a 4B student (Qwen3.5-4B) with SFT then DPO, and show how close it gets at what latency and cost. Written up as a case study for Medium.

**How to use:** do the steps in order; tick each box when done. Each step ends with a **Gate**: don't start the next step until it holds. Methods are in [`evaluation.md`](evaluation.md) and [`distillation_plan.md`](distillation_plan.md), commands in [`harness.md`](harness.md), numbers go in [`results.md`](results.md).

**Sets** ([`bench.md`](bench.md#splits-and-eval-sets)): `core` 300 from dev (teacher baseline, rollouts, 4B baseline), `quick` + `quick2` 65 from dev (validation for training choices), `core-test` 200 from test (4B before vs. after; final numbers only). All rule-scored.

**GPUs:** 0,1 serve the teacher (port 8001); 2 alternates between student (8003), training and judge (8002). Once teacher rollouts and DPO pair checks are done, all three GPUs can serve students.

## Done

- [x] Benchmark frozen (`eval-v1.9`), Claude-verified dev and test, rule scoring, no-model control
- [x] Teacher agent tuned: quick 0.970, quick2 0.969
- [x] SFT feasibility (quick2 0.719 → 0.875) and DPO feasibility (0.812 → 0.875)
- [x] Core sets built (`coreset.py`)

## Steps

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
