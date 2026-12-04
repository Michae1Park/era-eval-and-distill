# Post-training

Distill the teacher (Qwen3.6-27B, same agent harness) into a student of 8B or smaller. Every stage is measured on the debug set with the checks in [`evaluation.md`](evaluation.md).

## Training prompts

| Data | What | Size |
|---|---|---|
| [`training/data/train.jsonl`](../training/data/train.jsonl) | Task prompts with gold, same schema as the eval cases | 1,262 |

- **Disjoint from eval:** periods before 2025Q3; dev and test start at 2025Q3.
- **Held-out companies:** no TRIP or CART, so eval measures transfer to unseen companies.
- **Verifiable:** most tasks carry gold values, model-ref patterns or trajectories, so rollouts can be filtered without a judge.

## Stage 1: Rejection-sampled SFT

1. **Rollouts:** the teacher runs each train prompt n times through the locked harness.
2. **Filter:** keep a rollout only if it passes every deterministic check the task has gold for (numbers, refs, faithfulness, trajectory, abstention, canary). Prompts without gold go through the rubric verifier (the calibrated judge).
3. **Dedupe and balance:** at most m accepted rollouts per prompt; cap over-represented modes and categories.
4. **Train:** SFT on full multi-turn trajectories (tool calls and tool results), loss on assistant tokens only.

**Logged:**

| Signal | Breakdown |
|---|---|
| Rejection rate | Overall, by mode, category and failing check |
| Accepted data distribution | Mode, category, company, tools used, calls per trajectory, tokens |
| Prompt coverage | Prompts with zero accepted rollouts, and why |

## Stage 2: On-policy DPO

1. **Rollouts:** the SFT checkpoint runs each train prompt n times.
2. **Pairs:** for each prompt with a mix of outcomes, pair a verified win (passes all checks) with a real SFT failure. Where SFT never wins, the win may come from the teacher, logged separately.
3. **Balance:** pairs weighted toward the failure buckets SFT leaves highest.
4. **Train:** DPO from the SFT checkpoint.

**Logged:** pairs per failure bucket, share of on-policy vs. teacher wins, and chosen vs. rejected length (to catch length bias).

## Success criteria

| Comparison | Bar |
|---|---|
| SFT vs. small base | pass@1 ↑ with CI excluding 0; format errors and `bad_args` ↓ |
| DPO vs. SFT | Targeted buckets ↓; no safety regression; abstention balance held |
| Best student vs. teacher | Share of teacher pass@1 recovered, at its latency and cost |

## Status

Training code is TODO and goes in [`training/`](../training/).
