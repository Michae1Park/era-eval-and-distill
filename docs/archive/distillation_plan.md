# Distillation plan

> **Answers:** How do we distill the teacher into the 4B, and in what order?

Teacher: Qwen3.6-27B (AWQ INT4). Student: Qwen3.5-4B. Same agent harness, settings and scoring for both ([`distill_note.md`](distill_note.md#setup)). Training data comes only from `core` (300 dev tasks); every reported comparison is on `core-test` (200 held-out test tasks, k=4).

## Steps

| # | Step | Task set | Status |
|---|---|---|---|
| 1 | Teacher baseline | Full dev (530) | Done |
| 1b | Teacher on `core-test`: the ceiling | `core-test` | Done: 0.904 (0.889 before the 13 timeouts were rerun) |
| 2 | 4B baseline | Dev (465 of 530), `core-test` | Done |
| 3 | Pick `core` from the dev runs (balanced by mode and category, levels easy / gap / ceiling); pick `core-test` from the test split with the same mix | — | Done |
| 4 | SFT: teacher's passing runs on `core`, cleaned | `core` | Done |
| 5 | Eval SFT-4B | `core-test`; `core` via the k=8 sample | Done |
| 6 | Teacher fixes: sample SFT-4B k=8 on `core`, the teacher rewrites each bad step | `core` | Done (1,440 fixes) |
| 7 | Refinement: SFT on the teacher fixes (DAgger), from SFT-4B | `core` | Done |
| 8 | Eval refined 4B | `core-test` | Done: 0.905 (SFT 0.876) |
| 9 | RPO (DPO + SFT term) on the refined model's own runs: **efficiency pairs** (passing branch vs a slower, not more correct one). First tried with correctness pairs: 45 pairs, margin 0.05, did not train; stopped | `core` | Done: A lr 5e-5 ×3 (margin 1.66), B lr 5e-6 ×12 (margin 0.88) |
| 10 | Eval RPO A and B vs refined (no ablation) | `core-test` | Done: B 0.900, 8% fewer calls (A 0.894, no gain); adversarial fails up 9 → 14 |
| 11 | Teacher refinement: QLoRA the 27B teacher on the same refinement data and recipe as step 7, then AWQ int4 with the teacher's recipe | `core` | Done: loss 0.029, all rows at 24k; AWQ on 128 samples |
| 12 | Eval the refined teacher (same protocol as 1b: 16 workers, timeouts rerun at 4) | `core-test` | Done: 0.925 vs teacher 0.904 and refined 4B 0.905 |

## Step 7: refinement on teacher fixes

- **Data:** the chosen side of the teacher-fix pairs only, no rejected side. Each example is the student's conversation up to the bad step plus the teacher's step; loss on that step only.
- **Balance (as built):** fixes where the student answered and the teacher made another call instead are dropped (320), since they taught over-searching; at most 16 fixes per task; the 436 SFT conversations are mixed in as replay. 988 fix steps, 31% of them answers ([`distill_note.md`](distill_note.md#refinement-data-sft-on-teacher-fixes)).
- **Iterate** if one round helps and the refined model still has many bad steps on `core`.

## Steps 11–12: refined teacher (apples-to-apples)

- **Why:** the refined 4B (0.905) matched the raw teacher (0.904 after the timeout rerun; 0.889 before), but only the student got the refinement stage. Training the teacher on the same data with the same recipe measures distillation efficiency; both are still evaluated in a single pass. (Self-refine at inference was rejected: the student has no test-time loop, and a fix-the-failed-runs loop on `core-test` would use the test labels.)
- **Data:** `refine-core-k8-qwen36.jsonl`, the step 7 data with the fix rows' tool arguments re-rendered for the Qwen3.6 template (`True`/`False`/`None` → `true`/`false`/`null` in 344 rows; the only template difference). Replay conversations are rendered by the teacher's tokenizer at training time.
- **Training:** QLoRA (4-bit NF4 base from bf16 `Qwen/Qwen3.6-27B`), LoRA r16, lr 1e-4, 2 epochs. Max length 24k if a probe on the 8 longest rows fits (keeps all rows), otherwise 16k; stops if 16k does not fit. **Decision (2026-12-11): at 16k, drop the rows that do not fit and accept the small mismatch; no 4B rerun (finished steps are frozen).** At 16k that is 14 of 1,424 rows, all replay conversations (no teacher fixes), 5.4% of target tokens. Expect ~10–13 h.
- **Serving:** the adapter is merged into the bf16 base on CPU, shard by shard (`merge_lora.py`; RAM is too small for a full bf16 load), then AWQ int4 with the teacher's recipe (`quant/quantize_awq.py`: W4 asymmetric, group 32, MSE observer, `cyankiwi/calibration`, same skipped layers; 128 calibration samples, since 384 does not fit on one GPU) and the AWQ teacher's chat template, so the two teachers differ only by the fine-tuning.
- **Compare:** raw teacher vs refined teacher (does the recipe help the teacher?), and refined teacher vs refined 4B (gap after the same treatment).

## Step 9 (redone): efficiency RPO

- **Why redone:** correctness pairs (branch value: pass ≥ 0.75 vs ≤ 0.25) gave only 45 pairs from 35 mixed tasks; RPO reached a margin of 0.05 in 18 steps, so its eval was stopped after 60 runs (archived).
- **Target:** the refined model still takes long paths (budget stops 4.8% on `core-test` vs teacher 3.6%). When both paths pass, SFT cannot prefer the shorter one; a preference can.
- **Pairs (`build_rs_dpo.py --objective efficiency --calls-only`):** at each branch point, chosen = the cheapest branch with pass rate ≥ 0.75; rejected = a branch that is not more correct and uses ≥ 2 more and ≥ 1.3× the mean calls, or hits the budget in ≥ half its runs; ≥ 2 runs on the two branches; ≤ 8 per task. **Pairs whose chosen step is the final answer are dropped** (decided 2026-12-11): the goal is fewer, better-aimed calls, not earlier answers, and the pass check does not catch incomplete answers. From the existing 2,180 refined runs: 117 pairs from 63 tasks (82 answer-chosen pairs dropped), chosen 9.9 vs rejected 13.9 mean calls, rejected budget-stop rate 0.32.
- **Training:** at lr 5e-6 for 3 epochs (42 steps) the margin only reached 0.07 (teacher-fix DPO needed ~180 steps for 2.5), so two variants are trained and both evaluated (decided 2026-12-11): **A** lr 5e-5, 3 epochs; **B** lr 5e-6, 12 epochs. Both: SFT weight 1, β 0.1, early stop on.
- **Success:** fewer calls, less time, fewer budget stops than refined on `core-test`, with pass@1 holding; answer length and trajectory pass rate also checked against refined, since pass@1 alone misses incomplete answers. No SFT-only ablation (decided 2026-12-11).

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

## Robustness checks (inference only)

Refined 4B on `core-test`, no new training: the 4B prompt set (k=2), temperature 0.0 (k=1) and temperature 1.0 (k=2), each compared with the default run (prompt set 27b, temperature 0.2, k=4) by paired bootstrap on tasks. A new-company test (leave one company out of SFT) and paraphrased questions are not done: the first needs retraining and the second needs new task files in the frozen bench. Pipeline: `training/pipeline_robustness.sh`. Result (2026-12-14): the prompt set changes nothing (0.905 vs 0.905), temperatures 0.0, 0.5, 0.8 and 1.0 give 0.880, 0.895, 0.890 and 0.873 against 0.905 (none significant after Holm adjustment over five comparisons), pass^2 falls 0.073 at 1.0. Tables are in `distill_note.md` and the README Analysis section.

## Future work

- **Adversarial cases in the RPO set:** efficiency RPO (B) raised adversarial fails from 9 to 14 of 164 because the pair set had none. Add pairs or replay from passing adversarial runs on `core` so the preference step keeps safety behavior, then re-check adversarial fails alongside calls and pass@1.
