# Distillation plan

> **Answers:** How do we distill the teacher into the 4B, and in what order?

Teacher: Qwen3.6-27B (AWQ INT4). Student: Qwen3.5-4B. Same agent harness, settings and scoring for both ([`distill_note.md`](distill_note.md#setup)). Training data comes only from `core` (300 dev tasks); every reported comparison is on `core-test` (200 held-out test tasks, k=4).

## Steps

| # | Step | Task set | Status |
|---|---|---|---|
| 1 | Teacher baseline | Full dev (530) | Done |
| 1b | Teacher on `core-test`: the ceiling | `core-test` | Done: 0.889 (13 timeouts rerun later) |
| 2 | 4B baseline | Dev (465 of 530), `core-test` | Done |
| 3 | Pick `core` from the dev runs (balanced by mode and category, levels easy / gap / ceiling); pick `core-test` from the test split with the same mix | — | Done |
| 4 | SFT: teacher's passing runs on `core`, cleaned | `core` | Done |
| 5 | Eval SFT-4B | `core-test`; `core` via the k=8 sample | Done |
| 6 | Teacher fixes: sample SFT-4B k=8 on `core`, the teacher rewrites each bad step | `core` | Done (1,440 fixes) |
| 7 | Refinement: SFT on the teacher fixes (DAgger), from SFT-4B | `core` | Done |
| 8 | Eval refined 4B | `core-test` | Done: 0.905 (SFT 0.876) |
| 9 | RPO (DPO + SFT term) on the refined model's own runs: branch-value pairs | `core` | Running |
| 10 | Eval RPO | `core-test` | |

## Step 7: refinement on teacher fixes

- **Data:** the chosen side of the teacher-fix pairs only, no rejected side. Each example is the student's conversation up to the bad step plus the teacher's step; loss on that step only.
- **Balance (as built):** fixes where the student answered and the teacher made another call instead are dropped (320), since they taught over-searching; at most 16 fixes per task; the 436 SFT conversations are mixed in as replay. 988 fix steps, 31% of them answers ([`distill_note.md`](distill_note.md#refinement-data-sft-on-teacher-fixes)).
- **Iterate** if one round helps and the refined model still has many bad steps on `core`.

## Step 9: RPO

- **Loss:** DPO preference loss + SFT loss on the chosen step (weight 1), β 0.1, lr 5e-6, up to 3 epochs, early stop once the preference loss is low and flat.

- **Pairs (branch value, decided 2026-12-10):** in the refined model's runs of a task (k=4, topped up to k=32 on mixed tasks), find points where runs share the same actions so far and then take different actions. Rate each branch by the pass rate of the runs that took it. Pair the best branch's step (chosen, pass rate ≥ 0.75) against the worst's (rejected, ≤ 0.25), with at least 3 runs on the two branches together. Actions are compared by tool calls and arguments, not wording. Single-step pairs, so no loss on tool output.
- **More runs on mixed tasks (decided 2026-12-10):** on SFT-4B's k=8 sample branch value gives only ~23 pairs (21 tasks), since most branch points split 1 vs 1 or 7 vs 1. The refined model is sampled k=4 on all of `core`; tasks with both passing and failing runs get 28 more (k=32). All-pass and all-fail tasks have no informative branches and are not topped up.
- **Checks before training:** pairs that reward "more calls", argument dropping, or near-identical chosen and rejected.
- **Watch in training:** chosen log-probs falling while the margin grows.

## Alternatives for preference pairs (noted, not used)

| Method | Pair | Cost | Weakness |
|---|---|---|---|
| First difference | Passing vs failing run at the first differing step | Free | The first difference is often not the step that failed (tried on SFT-4B: no learning) |
| Error-anchored self-fixes | Bad step flagged by an error signal; chosen = the student's own resample from that point that runs cleanly | Low | Only detectable errors; only fixes the student can already make |
| KTO | Unpaired steps labelled good (passing runs) or bad (error signal) | Low | Weaker signal than pairs |
| Monte Carlo step value | Branch rollouts from each step of a failing run; the step where success drops most is the culprit | High (full agent runs per branch) | Accurate but days of compute here |
| Whole-run pairs, tool output masked | Passing vs failing run with tool-result tokens excluded from the loss | Custom DPO loss | Credit still spread over the run |
| Teacher fixes as pairs | Teacher's step vs the student's bad step | Teacher time | Tried: tripled budget stops and added safety fails |

## Retrieval device

From step 8 on, retrieval (Qwen3-Embedding-0.6B embedder, bge-reranker-v2-m3 reranker) runs on the GPU instead of the CPU, to remove the CPU bottleneck. Same models and settings; only numerics differ. Earlier evals (base, SFT, teacher on `core-test`) used CPU retrieval.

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
