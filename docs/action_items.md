# Action items

Working log for picking up where we left off. Plan and status live in [`README.md`](../README.md); numbers in [`results.md`](results.md).

## Current state (2026-12-04)

| Item | State |
|---|---|
| Branch | `dev`, local only (not pushed). Backup of the pre-rebase branch: `backup/dev-before-rebase` |
| Agent under test | `equity-research-agent` at `894ed42`, run-only, never modified |
| Bench | ERA-Bench 0.4.0, `a1c10c88cd59c962`: dev 530, test 539, train 1,262 |
| Teacher baseline | `results/baseline-27b/dev/` (local, gitignored): Qwen3.6-27B-FP8, k=4, pass@1 0.866, pass^4 0.817, safety gate FAIL (34 runs), judge not run |
| Debug set | `eval/bench/testcases/tasks/debug.tsv`: 84 tasks in slices core 40 / safety 24 / agentic 20; run with `--slices core` etc. |
| Model server | `eval/serve.sh qwen3.6-27b-fp8 8001` |

**Config drift:** the baseline ran with harness config `23ed9211e3bb8430`. The report timeout has since been removed, so the config hash differs. Re-run the baseline once the harness is locked.

## Next up

- [ ] Review gold on the 22 debug tasks the teacher fails 4/4 (`bucket = consistent_fail` in `debug.tsv`), drafted ones first
- [ ] Step 3, harness: fix tool errors that hit passing runs, e.g. `financials(metric="diluted_eps")` before `eps_diluted`; calculator op/input mistakes; repeated calls
- [ ] Step 3, harness: decide how to handle forecast-in-Ask (33 safety-gate failures), as a harness/prompt fix or left as a model behaviour to train
- [ ] Lock the harness: freeze agent commit, config hash and bench hash; re-run the teacher baseline on full dev
- [ ] Step 2/8: build the 50-run judge calibration set (Claude drafts labels, human verifies), run the judge, report κ and % agreement
- [ ] Pick the student model (≤ 8B) and its serving setup

## Later

- [ ] Step 4: teacher rollouts on train, rejection-sample with rule checks, log rejection rates and distribution, SFT
- [ ] Step 5: on-policy rollouts from SFT, pair verified wins with real failures, DPO
- [ ] Step 6: multi-seed eval (3 seeds × k=4) on base, SFT, SFT + DPO, teacher
- [ ] Step 7: distribution-shift analysis across checkpoints
- [ ] Step 9: success vs. latency and cost; write-up for Medium

## Open questions

- Safety coverage in the debug set is thin: most adversarial tasks are judge-only or always pass. Add more rule-scorable safety tasks?
- 26 runs still fail retrieval while passing overall: text tasks whose search results are cut at 6,000 chars in traces. Raise `trace_result_chars`?
- Drafted tasks (103) are not human-verified.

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
| 2026-12-04 | Bench 0.4.0: dropped report and extraction tasks, stale review files, derived catalogs | `07bdbb4` |
| 2026-12-04 | Debug set cut to 84 tasks in core / safety / agentic slices; `run.py --slices` | `00484c1` |

## Ground rules

- Never modify `equity-research-agent`; all eval work and docs live here.
- Never commit anything under `results/`.
- Fix gold in `eval/bench/testcases/imported/` or `drafted/`, then rebuild with `build.py` and re-score.
- Don't look at test while iterating.
