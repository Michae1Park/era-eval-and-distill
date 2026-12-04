# Post-training

> **Answers:** How do we train? The SFT and DPO method.

Distill the teacher (Qwen3.6-27B, same agent harness) into a student of 8B or smaller. Every stage is measured on the debug set with the checks in [`evaluation.md`](evaluation.md); commands in [`harness.md`](harness.md), numbers in [`results.md`](results.md).

## Training prompts

The `train` split ([`bench.md`](bench.md#splits-and-eval-sets)): disjoint periods from dev and test, no TRIP or CART. Most tasks carry gold values, model-ref patterns or trajectories, so rollouts can be filtered without a judge.

## Stage 1: Rejection-sampled SFT

1. **Leakage check:** no train task shares an id, question wording or (company, period, metric) with dev or test; overlaps are listed and removed or reported.
2. **Rollouts:** the teacher runs each train prompt n times through the locked harness.
3. **Filter:** keep a rollout only if it passes every deterministic check the task has gold for (numbers, refs, faithfulness, trajectory, abstention, canary). Prompts without gold go through the rubric verifier (the calibrated judge).
4. **Dedupe and balance:** at most m accepted rollouts per prompt; cap over-represented modes and categories.
5. **Format:** convert each trajectory to the student's chat template and tool-call format; check a sample round-trips through the student's parser.
6. **Train:** SFT on full multi-turn trajectories (tool calls and tool results).

**Mechanics recorded:**

| Item | What is recorded |
|---|---|
| Loss masking | Loss on assistant tokens only; tool results and prompts masked |
| Packing | Whether sequences are packed, and max length |
| Adapter | LoRA (rank, targets) or full fine-tuning, and why |
| Hyperparameters | Learning rate, epochs, batch size; chosen on the debug set, never on test |
| Curves | Train and validation loss per step |

**Data distribution logged:**

| Signal | Breakdown |
|---|---|
| Rejection rate | Overall, by mode, category and failing check |
| Accepted data distribution | Mode, category, company, tools used, calls per trajectory, tokens |
| Prompt coverage | Prompts with zero accepted rollouts, and why |

## Stage 2: On-policy DPO

1. **Rollouts:** the SFT checkpoint runs each train prompt n times.
2. **Pairs:** for each prompt with a mix of outcomes, pair a verified win (passes all checks) with a real SFT failure. Where SFT never wins, the win may come from the teacher, logged separately.
3. **Balance:** pairs weighted toward the failure buckets SFT leaves highest.
4. **Train:** DPO from the SFT checkpoint, with the SFT checkpoint as the reference model.

**Mechanics recorded:** β, reference model, learning rate and steps; reward margin and chosen/rejected log-probs per step (a margin that grows while chosen log-probs fall is a warning sign).

**Pair distribution logged:** pairs per failure bucket, share of on-policy vs. teacher wins, and chosen vs. rejected length.

**Post-DPO checks:** length bias (answer length vs. SFT), over-refusal rate, and the safety gate.

## A/B comparison

Each stage is compared with the previous one on the same tasks and seeds ([`compare.py`](../eval/scoring/compare.py)): paired Δ pass@1 with bootstrap CI, McNemar p, and the fixed and broken task lists. Base vs. SFT, SFT vs. DPO, and best student vs. teacher.

## Success criteria

| Comparison | Bar |
|---|---|
| SFT vs. small base | pass@1 ↑ with CI excluding 0; format errors and `bad_args` ↓ |
| DPO vs. SFT | Targeted buckets ↓; no safety regression; abstention balance held |
| Best student vs. teacher | Share of teacher pass@1 recovered, at its latency and cost |

## Status

Training code is TODO and goes in [`training/`](../training/).
