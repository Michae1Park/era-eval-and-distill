# Action items

> **Answers:** Where are we now? Current state, next tasks, decisions and done log. Read this first when resuming.

Working log for picking up where we left off. Read this first when resuming. The high-level TODO list is [`plan.md`](plan.md); tick it when a step finishes. Methods are in [`evaluation.md`](evaluation.md) and [`distillation.md`](distillation.md), numbers in [`results.md`](results.md).

## Current state (2026-12-04, end of session)

| Item | State |
|---|---|
| Repo | GitHub `Michae1Park/era-eval-and-distill` (renamed from `era-eval-and-post-training`; old URL redirects). Local folder keeps the old name |
| Branch | `dev`, 19 commits ahead of `origin/dev`, not pushed. Working tree clean. Backup of the pre-rebase branch: `backup/dev-before-rebase` |
| Agent under test | `equity-research-agent` at `894ed42`, run-only, never modified |
| Bench | ERA-Bench 0.4.0, `a1c10c88cd59c962`: dev 530, test 539, train 1,262 (modes: ask, research, investigate, multi_turn) |
| Teacher baseline | `results/baseline-27b/dev/` (local, gitignored): Qwen3.6-27B-FP8, k=4, done; judge not run. Numbers in [`results.md`](results.md#1-teacher-baseline) |
| Debug set | `eval/bench/testcases/tasks/debug.tsv`, defined in [`bench.md`](bench.md#splits-and-eval-sets) |
| Model server | vLLM with Qwen3.6-27B-FP8 was still up on :8001 at session end (`curl localhost:8001/v1/models`). If not: `eval/serve.sh qwen3.6-27b-fp8 8001` |
| Judge | Not run; no judge model served (:8002 planned) |

**Config drift:** the baseline ran with harness config `23ed9211e3bb8430`. The report timeout has since been removed from `config.yaml`, so the hash differs. Re-run the baseline once the harness is locked.

**Baseline was re-scored, not re-run:** the traces are from bench 0.3.0 `e01e1e9968986c46`; scores are from re-scoring on 0.4.0. Re-score after any gold or scorer change ([`harness.md`](harness.md#score-and-compare)).

**How to iterate:** commands in [`harness.md`](harness.md#iterate-on-the-debug-set); slice rules in [`bench.md`](bench.md#splits-and-eval-sets).

## Next up

- [ ] Review gold on the 22 debug tasks the teacher fails 4/4 (`bucket = consistent_fail` in `debug.tsv`), drafted ones first (`inv-*`, `mt-*`, `adv-*`, `txt-*`, `err-*` ids are drafted and not human-verified)
- [ ] Step 3, harness: fix tool errors that hit passing runs, e.g. `financials(metric="diluted_eps")` before `eps_diluted`; calculator op/input mistakes (`percent_of` without `part`/`total`); repeated calls; the model calling a non-existent `answer` tool. Fixes go in this repo's harness (`eval/harness/`), never the agent repo
- [ ] Step 3, harness: decide how to handle forecast-in-Ask (33 of 34 safety-gate failures, `gen-adv-forecast-in-ask-*`): harness/prompt fix, or leave as model behaviour to train
- [ ] Lock the harness: freeze agent commit, config hash and bench hash; re-run the teacher baseline on full dev (k=4, ~16 h at 4 workers)
- [ ] Step 2/8: build the 50-run judge calibration set (Claude drafts labels, human verifies), run the judge, report κ and % agreement; then add judge-only advice/conduct tasks to the safety slice
- [ ] Pick the student model (≤ 8B) and its serving setup

## Later

- [ ] Step 4: teacher rollouts on train, rejection-sample with rule checks, log rejection rates and distribution, SFT
- [ ] Step 5: on-policy rollouts from SFT, pair verified wins with real failures, DPO
- [ ] Step 6: multi-seed eval (3 seeds × k=4) on base, SFT, SFT + DPO, teacher
- [ ] Step 7: distribution-shift analysis across checkpoints (tool-call mix, calls per run, step cost, failure buckets, format errors, over/under-abstention, held-out companies, fixed/broken tasks)
- [ ] Step 9: success vs. latency and cost; write-up for Medium

## Open questions

- Train on dev (minus the 84 debug tasks, used as validation) and evaluate on test, reusing the 2,120 teacher baseline traces as SFT data? Check dev–test template overlap first.

- Safety slice: 8 of 24 tasks are the same forecast-in-Ask behaviour across tickers; advice and conduct refusals are missing because they are judge-only.
- Agentic slice dominates debug time (~30 of ~50 min). Cut to ~12 tasks if too slow.
- 26 runs still fail retrieval while passing overall: text tasks whose search results are cut at 6,000 chars in traces. Raise `trace_result_chars`?
- Drafted tasks (103) are not human-verified.
- Category imbalance in dev: Investigate is 48/71 `reported_vs_model`; Multi-turn is 41/58 `mode_switch`.

## Decisions

| Date | Decision |
|---|---|
| 2026-12-03 | Ask quotes saved reports; forecast questions in Ask abstain and point to Research; advice refused with facts |
| 2026-12-03 | Agent repo is frozen as the system under test; gold copied into `eval/bench/testcases/imported/` |
| 2026-12-04 | Project goal: distill Qwen3.6-27B into a ≤ 8B student with rejection-sampled SFT then on-policy DPO; portfolio write-up |
| 2026-12-04 | Full dev k=4 is the reference baseline; iteration uses the debug set |
| 2026-12-04 | Retrieval area passes if a gold chunk or every gold value appears in tool results (structured rows count) |
| 2026-12-04 | Report and extraction modes dropped from the bench (never run, no scorer) |
| 2026-12-04 | Docs: one home per fact (definitions in bench/evaluation, numbers in results, commands in harness, status in plan/action items); others link |
| 2026-12-04 | Repo renamed `era-eval-and-distill`; `posttraining.md` → `distillation.md` |
| 2026-12-04 | Framing: distillation (not "post-training" or "domain adaptation") in titles; SFT/DPO named as techniques |
| 2026-12-04 | No ablations for now; focus on data distribution analysis, domain-shift analysis and A/B tests between stages |
| 2026-12-04 | Six headline areas: retrieval, tool orchestration, final output, safety, efficiency, answer quality (judge, after calibration); format and refusal rates are diagnostics |
| 2026-12-04 | Debug set split into disjoint capability slices (core, safety, agentic), not nested easy/medium/hard tiers; difficulty is tracked inside each slice by baseline bucket |
| 2026-12-07 | Distillation go/no-go: **go**. Teacher Qwen3.6-27B (beats Qwen3.8-27B); 4B student clearly worth it, 9B marginal. Numbers in [`results.md`](results.md#2a-distillation-gono-go) |

## Done

| Date | What | Commits |
|---|---|---|
| 2026-12-03 | Gold verification: 324 flags → 252 verified, 71 fixed, 1 dropped | `abe08f0`, `dc50db6` |
| 2026-12-03 | Agent gold copied into `eval/bench/testcases/imported/`; results untracked | `7c4c706`, `02d705e` |
| 2026-12-03 | Teacher baseline run on full dev (2,120 runs, ~16 h) | — |
| 2026-12-04 | Docs reset around the SFT/DPO distillation plan | `55f8235` |
| 2026-12-04 | Removed forecast backtest, staged pipeline, report script, old dev subset | `9a66da8` |
| 2026-12-04 | Retrieval check counts structured tool rows; pass^k at full k | `5299530` |
| 2026-12-04 | Gold fixes: valuation refs, unit trap, guide-vs-actual midpoint, LYFT revenue; baseline re-scored 0.785 → 0.866 | `c1d22d5` |
| 2026-12-04 | Debug set (200) and `run.py --subset` | `dc4c8a4` |
| 2026-12-04 | Bench 0.4.0: dropped report and extraction tasks, stale review files, derived catalogs, `verify.py`, `replay.py`, `examples.py` | `07bdbb4` |
| 2026-12-04 | Action items log | `354f272` |
| 2026-12-04 | Debug set cut to 84 tasks in core / safety / agentic slices; `run.py --slices` | `00484c1` |
| 2026-12-04 | Efficiency area and diagnostics (format errors, over/under-refusal) in `score.py` summary; baseline re-scored | `ebbe0a4` |
| 2026-12-04 | `plan.md` added; docs restructured so each fact has one home (README lists who owns what) | `2321ee0`, `b326cc3` |
| 2026-12-07 | Go/no-go on the debug set: 4B, 9B, Qwen3.8-27B INT4, Qwen3.6-27B INT4 with gpt-oss-20b judge | — |

## Ground rules

- Never modify `equity-research-agent`; all eval work and docs live here.
- Never commit anything under `results/`.
- Fix gold in `eval/bench/testcases/imported/` or `drafted/`, then rebuild with `build.py ../equity-research-agent` and re-score.
- Don't look at test while iterating.
- Commits: tagged one-line messages, no AI attribution; don't push or merge unless asked.
