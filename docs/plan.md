# Plan

> **Answers:** What are we doing? The 9 steps, as a high-level TODO list. Status lives in [`action_items.md`](action_items.md).

**Goal:** evaluate the equity-research-agent, then distill its teacher (Qwen3.6-27B) into a student of 8B or smaller with SFT and DPO, and show how close it gets at what latency and cost. Written up as a case study for Medium.

The steps are iterated several times. This is the high-level TODO list; day-to-day detail lives in [`action_items.md`](action_items.md).

## Eval

- [x] **1. Cap the eval set.** Keep the full-dev teacher baseline and benchmark as the reference; extract the most useful tasks into a small, categorized debug set (50–300). → 84 tasks in core / safety / agentic slices
- [ ] **2. Human judge calibration.** Keep it small; measure Cohen's κ and % agreement.
- [ ] **3. Lock the agent harness.** Improve it first (expect a lot of work here), then freeze agent commit, config and bench hashes and re-run the baseline.

## Data

- [ ] **4. Rejection sampling → SFT.** Generate teacher rollouts on train, filter with deterministic checks and rubric verifiers, log rejection rates and data distribution, run SFT.
- [ ] **5. On-policy rollouts → DPO.** Roll out from the SFT checkpoint, pair verified wins against real SFT failures, run DPO.

## Eval and shift analysis

- [ ] **6. Multi-seed eval** on base → SFT → DPO.
- [ ] **7. Distribution-shift analysis** across checkpoints, critical-path signals only:
  - [ ] Tool-call distribution
  - [ ] Step costs (tokens and seconds per step and per run)
  - [ ] Failure buckets
  - [ ] Calls per run and stop reasons (looping, early stops, step limits)
  - [ ] Format errors (invalid tool calls, unknown tools, unparseable answers)
  - [ ] Over- vs. under-abstention
  - [ ] Held-out companies (TRIP, CART)
  - [ ] Fixed / broken tasks per stage
- [ ] **8. Judge calibration.** Use a deterministic check wherever possible; validate the LLM judge on 50 human-verified examples (drafted by Claude) and report agreement.

## Decision and summary

- [ ] **9. Task success vs. latency and cost** across small base → small SFT → small SFT + DPO → Qwen3.6-27B (or a newer larger Qwen).
- [ ] **Write-up:** case study for Medium.
