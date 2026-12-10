# Distillation plan

> **Answers:** How do we distill the teacher into the 4B, and in what order?

Teacher: Qwen3.6-27B (AWQ INT4). Student: Qwen3.5-4B. Same agent harness, settings and scoring for both ([`distill_note.md`](distill_note.md#setup)). Training data comes only from `core` (300 dev tasks); every reported comparison is on `core-test` (200 held-out test tasks, k=4).

## Steps

| # | Step | Task set | Status |
|---|---|---|---|
| 1 | Teacher baseline | Full dev (530) | Done |
| 1b | Teacher on `core-test`: the ceiling | `core-test` | Running |
| 2 | 4B baseline | Dev (465 of 530), `core-test` | Done |
| 3 | Pick `core` from the dev runs (balanced by mode and category, levels easy / gap / ceiling); pick `core-test` from the test split with the same mix | — | Done |
| 4 | SFT: teacher's passing runs on `core`, cleaned | `core` | Done |
| 5 | Eval SFT-4B | `core-test`; `core` via the k=8 sample | Done |
| 6 | Teacher fixes: sample SFT-4B k=8 on `core`, the teacher rewrites each bad step | `core` | Done (1,440 fixes) |
| 7 | Refinement: SFT on the teacher fixes (DAgger), from SFT-4B | `core` | Next |
| 8 | Eval refined 4B | `core-test` | |
| 9 | DPO on the refined model's own runs: passing vs failing runs of the same task | `core` | |
| 10 | Eval DPO | `core-test` | |

## Step 7: refinement on teacher fixes

- **Data:** the chosen side of the teacher-fix pairs only, no rejected side. Each example is the student's conversation up to the bad step plus the teacher's step; loss on that step only.
- **Balance:** most fixes are "make another tool call". Add answer steps (the teacher's fixes that answer, and SFT-4B's own correct answer steps from passing runs) so the model keeps learning when to stop.
- **Iterate** if one round helps and the refined model still has many bad steps on `core`.

## Step 9: DPO

- **Pairs:** from the refined model's k=8 runs on `core`; chosen = a passing run, rejected = a failing run of the same task.
- **Checks before training:** pairs that reward "more calls", argument dropping, or near-identical chosen and rejected.
- **Watch in training:** chosen log-probs falling while the margin grows.

## Metrics for every eval

| Metric | Why |
|---|---|
| pass@1, paired with the previous step (task-clustered bootstrap CI) | Main result |
| Safety fails | Must not regress |
| Answered vs out of budget vs timeout; median time | DPO on step-level fixes tripled budget stops |
| By mode and company | Where the gain comes from |

## Success criteria

| Comparison | Bar |
|---|---|
| SFT vs 4B base | pass@1 ↑ with CI excluding 0 — met (+0.149) |
| Refined vs SFT, DPO vs refined | pass@1 ↑ or equal; no rise in safety fails or budget stops |
| Best student vs teacher | Share of the teacher's `core-test` pass@1 recovered |
