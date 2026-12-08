# Plan

> **Answers:** What are we doing? The 9 steps, as a high-level TODO list. Status lives in [`action_items.md`](action_items.md).

**Goal:** evaluate the equity-research-agent, then distill its teacher (Qwen3.6-27B) into a student of 8B or smaller with SFT and DPO, and show how close it gets at what latency and cost. Written up as a case study for Medium.

The steps are iterated several times. This is the high-level TODO list; day-to-day detail lives in [`action_items.md`](action_items.md).

## Eval

- [x] **1. Cap the eval set.** Keep the full-dev teacher baseline and benchmark as the reference; extract the most useful tasks into a small, categorized debug set (50–300). → 84 tasks in core / safety / agentic slices
- [ ] **2. Human judge calibration.** Keep it small; measure Cohen's κ and % agreement.
- [ ] **3. Lock the agent harness.** Improve it first (expect a lot of work here), then freeze agent commit, config and bench hashes and re-run the baseline.

## Data

- [ ] **4. Rejection sampling → SFT.** Generate teacher rollouts on train, filter with deterministic checks and rubric verifiers, run SFT.
  - [ ] Leakage check: train vs. dev and test (shared tasks, reused question wording)
  - [ ] Data distribution analysis: rejection rates by mode, category and failing check; accepted mix by mode, category, company, tools, calls and tokens; prompts with no accepted rollout
  - [ ] Convert trajectories to the student's chat template and tool-call format
  - [ ] SFT mechanics: loss on assistant tokens only, packing, LoRA or full fine-tuning (choice and reason recorded), learning rate and epochs chosen on the debug set, loss curves logged
- [ ] **5. On-policy rollouts → DPO.** Roll out from the SFT checkpoint, pair verified wins against real SFT failures, run DPO.
  - [ ] Pair distribution analysis: pairs per failure bucket, on-policy vs. teacher wins, chosen vs. rejected length
  - [ ] DPO mechanics: β and reference model recorded; reward margin and chosen/rejected log-probs monitored during training
  - [ ] Post-DPO checks: length bias, over-refusal, safety gate

## Eval and shift analysis

- [ ] **6. Multi-seed eval and A/B tests** on base → SFT → DPO (and the teacher).
  - [ ] 3 seeds × k=4 per checkpoint: mean ± std and pooled 95% CI
  - [ ] A/B each stage against the previous one on the same tasks: paired Δ with bootstrap CI, McNemar p, fixed and broken tasks
- [ ] **7. Distribution and domain-shift analysis** across checkpoints, critical-path signals only:
  - [ ] Tool-call distribution
  - [ ] Step costs (tokens and seconds per step and per run)
  - [ ] Failure buckets
  - [ ] Calls per run and stop reasons (looping, early stops, step limits)
  - [ ] Format errors (invalid tool calls, unknown tools, unparseable answers)
  - [ ] Over- vs. under-abstention
  - [ ] Domain shift: held-out companies (TRIP, CART), later periods than training, hand-written vs. templated tasks
  - [ ] Fixed / broken tasks per stage
  - [ ] Notable failures and what didn't work, for the write-up
- [ ] **8. Judge calibration.** Use a deterministic check wherever possible; validate the LLM judge on 50 human-verified examples (drafted by Claude) and report agreement.

## Core-set iteration (from 2026-12-08)

Same pattern as the feasibility runs: pilot on a few tasks, run on the core sets, gate. Sets in [`bench.md`](bench.md#splits-and-eval-sets). GPUs 0,1 serve the teacher; GPU 2 alternates student, training and judge.

- [ ] **0. Prerequisites.** Full-dev teacher run finished; `agent.prompt_set: 27b` in config, tag `eval-v1.10`; leakage check train vs. dev/test.
- [ ] **1. Judge calibration.** Gemma 4 judge on GPU 2 (26B-A4B AWQ 4-bit if it fits 16 GB with ~16k context, else the largest Gemma 4 that does). Claude labels ~60 runs on `judge-cal` (teacher + 4B base per task, for failures); user spot-checks ~10. Cohen's κ, Gwet's AC1 (skewed prevalence), % agreement, confusion per dimension; judge vs. rule on runs both score; test-retest; length bias; self-preference probe. Tune prompt, rubric and vote count on `judge-cal` only. Bar κ ≥ 0.6 per dimension.
- [ ] **2. Rejection-sampled rollouts.** Pilot 20 tasks × 2, then `core-train` 200 × 2 (~4 h). Filters: rule pass, no tool errors (except recovering from injected ones), no forced answer, required tools, judge pass on text tasks, ≤ 2 kept per task. Report acceptance by mode, category, company, answer type and teacher difficulty; rejections by failing check; prompts with no accepted rollout; accepted mix vs. `core-dev` (TV distance); tool histogram, calls, turns, tokens, > 16k share; near-duplicates.
- [ ] **3. SFT.** 2-3 configs (learning rate, epochs) on `core-dev` k=4. Loss curves; pass@1 by mode and category; fixed/broken vs. base; % of teacher recovered; format errors.
- [ ] **4. DPO.** SFT on-policy rollouts on `core-train` (n=4); step pairs plus recovery pairs. Pair stats; β, reward margin, chosen/rejected log-probs. Step 3 analysis plus length bias, over-refusal, safety gate.
- [ ] **5. Multi-seed on `core-test`.** Base, SFT, SFT + DPO: 3 eval seeds × k=4; teacher 1 seed × k=4. Mean ± std, 95% CI; paired Δ, McNemar, fixed/broken per stage. Eval seeds only, no training seeds.
- [ ] **6. Behaviour shift.** Tool-call mix, calls per run and stop reasons, step cost, failure buckets, format errors, over/under-abstention, held-out companies, and recovery after a tool error (fix vs. repeat vs. give up).
- [ ] **7. Judge re-validation.** Claude labels ~30 runs from SFT and DPO outputs; agreement with the step 1 prompt frozen.
- [ ] **8. Success vs. cost.** pass@1 (and validated judge dimensions) vs. GPU-seconds, tokens and p50/p95 seconds per task for base, SFT, SFT + DPO and teacher; Pareto plot and throughput table.
- [ ] **Side study: next-quarter forecasts vs. consensus.** Protocol committed before scoring.
  - Backtest 2026 Q1-Q3 (8 companies, 24 forecasts): all reported after Qwen3.6 (2026-04-22) and Qwen3.5 (2026-02) were released, so no base model saw the actuals. Forward test 2026Q4 (8 forecasts) committed now, scored after Feb 2027 reports
  - One step ahead, as-of the day before each earnings date, filings only (analysts know more, so the bias runs against the agent); history from 2022Q1 (≥ 8 quarters, skips COVID)
  - Forecasters: naive seasonal, agent defaults (no LLM), teacher, 4B base, 4B SFT + DPO, Alpha Vantage final consensus; k=4 per forecast
  - Metrics: error scaled by price and by the company's typical surprise, each against the actual on its own basis (GAAP vs. street); beat/miss vs. the always-beat base rate; paired tests, minimum detectable effect stated, descriptive claims
  - Leak guard: `core-train` rollouts run with as-of capped at 2026-04-01 so SFT/DPO data has no 2026 actuals; 2025 quarters only in a separate table, gated by a no-tools recall probe
  - Restores `eval/forecast/` from `9a66da8^`

## Decision and summary

- [ ] **9. Task success vs. latency and cost** across small base → small SFT → small SFT + DPO → Qwen3.6-27B (or a newer larger Qwen).
- [ ] **Write-up:** case study for Medium.
