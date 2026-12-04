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

## Decision and summary

- [ ] **9. Task success vs. latency and cost** across small base → small SFT → small SFT + DPO → Qwen3.6-27B (or a newer larger Qwen).
- [ ] **Write-up:** case study for Medium.
