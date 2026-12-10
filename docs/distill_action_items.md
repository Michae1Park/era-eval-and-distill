# Distillation action items

Read this file first when picking up the work. Results go in [`distill_note.md`](distill_note.md).

## In progress

**SFT set from `core`: built.** `training/data/sft-core.jsonl` has 220 runs, 436 conversations (`training/select_sft.py`, funnel in `distill_note.md`). Built from replayed traces: `training/replay_traces.py` replays a run's traces through the agent at the baseline commit, and its telemetry writes `telemetry.db` for `build_sft.py`. Replay results in `results/replay-core-teacher/` (1,043 match, 53 mismatch, 1 error).

**Data and eval statistics: done** except per-company on `core-test`, which needs 4B runs there. Results in `distill_note.md`: power, near-duplicates, teacher vs 4B by mode and company (`training/data_stats.py`), token weighting, label-noise audit.

**SFT on `sft-core.jsonl` (started 2026-12-09):** LoRA r16, lr 1e-4, 2 epochs, `--max-len 122880`, output `training/runs/core-sft` (log `training/runs/core-sft/train.out`). Restart:
```bash
taskset -c 16-31 training/.venv/bin/python training/sft.py training/data/sft-core.jsonl --out training/runs/core-sft --max-len 122880
```
Then: 4B base on `core-test`, k=4.
- **Done:** 110 steps in 28 min, train loss 0.049; adapter and merged model in `training/runs/core-sft/`.

**Base vs SFT 4B on `core-test`: done.** SFT 0.876 vs base 0.728 pass@1 (paired +0.149, CI 0.108–0.191); safety fails 31 → 1. Tables in `distill_note.md`.

**DPO on `core` (since 2026-12-09 21:35 KST), unattended via `training/pipeline_dpo_core.sh`, log `results/logs/pipeline-dpo-core.log`:**
1. SFT model sampled on `core`, k=8, with telemetry (`core-4b-sft-k8-2314fd7`, 2,400 runs, SFT server alone on 8004 at 0.85).
2. Score; serve the teacher as `Qwen/Qwen3.6-27B-FP8` on 8001 (the AWQ build is not on this machine).
3. `build_dpo.py` step-level pairs → `training/data/dpo-core-k8.jsonl`; `dpo.py` β 0.1, lr 5e-6, **1 epoch** (≈10× the quick-set pairs) → `training/runs/core-sft-dpo`.
4. Serve on 8005; `core-test` k=4 as `core-test-4b-sft-dpo-core-2314fd7`; paired stats vs SFT.

**Status 2026-12-10 09:00:** step 1 done (2,400/2,400 ok, finished 03:01); scored, safety gate FAIL (7 of 496 rule-checked runs); step 3 `build_dpo.py` running since 03:05, no progress counter, output not written yet. The log has ~1,100 `attempt to write a readonly database` errors from the agent's telemetry during replay (harmless: the builder's tool replay tries to log to the main checkout's `data/telemetry.db`, which is open read-only; `telemetry._write` swallows the error and tool results are unaffected). At 14:30, 3,017 teacher requests done (~45/h lately, total unknown).

**Teacher pairs built (15:57):** 3,618 bad steps → 1,564 pairs from 176 tasks. Check found 124 pairs where the teacher's "fix" was the same call with arguments dropped, which slips past the repeated-call check (63 of them in `err-kpis-badgateway-bkng-room-nights`, after an injected 502). Stopped training, removed them with `training/filter_dpo.py` → **1,440 pairs** (`dpo-core-k8-filtered.jsonl`; original kept), restarted at 16:10. The pipeline now skips building when the pairs exist and trains on the filtered file. RS pairs had none.

**2026-12-10 19:15:** vLLM for the DPO evals lowered from 0.85 to 0.40 of the GPU (the 4B needs ~9 GB; the rest was unused KV cache) so RS-DPO trains alongside the teacher-fix eval. The teacher-fix eval was stopped at 57/800 and resumed (in-flight runs redone). The RS pipeline now trains first, then waits for the teacher-fix pipeline before its own eval. Only one GPU (L40S) here.

**RS-DPO dropped (2026-12-10 20:30):** trained (`runs/core-sft-dpo-rs`, 36 steps) but did not learn: reward margin ~0.03, pair accuracy ~0.58 vs teacher-fix DPO margin 2.5, accuracy 0.99. Not evaluated; pipeline stopped. Comparison is base vs SFT vs SFT+DPO (teacher fixes).

**Second DPO arm, rejection sampling (decided 2026-12-10):** `training/build_rs_dpo.py` pairs a passing and a failing k=8 run of the same task at the first step where they differ (same step-level format as the teacher pairs; ≤8 per task). 53 tasks have both outcomes → **281 pairs from 47 tasks** (`training/data/dpo-rs-core-k8.jsonl`); 173 diverge at the first step. Queued behind the teacher-fix pipeline: `training/pipeline_dpo_rs_core.sh` (log `results/logs/pipeline-dpo-rs-core.log`) trains `runs/core-sft-dpo-rs` with the same settings, serves it on 8006, evals `core-test-4b-sft-dpo-rs-core-2314fd7`, stats vs SFT and vs teacher-fix DPO. Final comparison: base vs SFT vs SFT+DPO (teacher fixes) vs SFT+DPO (rejection sampling).

No dev split: DPO settings are fixed in advance and `core-test` is used once.

Dry run on the first ~700 sampled runs (no teacher): 875 bad steps (bad_answer 306, repeated_call 272, not_found 226, failed_answer 39, calculation_error 26). Fixed before the real run:
- Telemetry went to the agent worktree (relative `ERA_TELEMETRY_DB` resolves there); `results/core-4b-sft-k8-2314fd7/telemetry.db` is a symlink to it. **Use an absolute `ERA_TELEMETRY_DB` path.**
- `training/.venv` lacked the agent's packages (langgraph, sentence-transformers, …); installed, nothing else changed.
- `build_dpo.py` loaded the main agent checkout; it now uses the run's recorded config (`run.json`).

RFT skipped (decided 2026-12-10): the chain is SFT → sample → DPO; comparison is base vs SFT vs SFT+DPO. Scripts `build_sft.py`/`select_rft.py` stay unused.

Then: `compare_runs.py core-test.tsv <SFT> <DPO>` into `distill_note.md`.



## Decisions (2026-12-09)

- Allow at most 1 recovered tool error per run (injected errors not counted).
- Weight toward gap tasks and what the 4B finds hard, balanced across modes. About 20% easy runs as replay, covering safety categories.
- Drop the 5 `core` tasks whose question matches a `core-test` question (all easy).
- Also drop the 3 `core` tasks whose question is near-identical (embedding cosine ≥ 0.98) to a `core-test` question.

## Next

- Decide: plain per-token loss (recommended; weighting schemes change little), and whether to drop investigate runs that skip the "why" (2 of 30 in the audit).
- (4) Run the 4B base on `core-test` with k ≥ 4, then per-company reporting.
- Train the 4B on `sft-core.jsonl`.

## Machine state

**CPU cores 0–15 are faulty: pin every process to 16–31 (`taskset -c 16-31`).** Unpinned processes segfault at random.

| What | State | How to restore |
|---|---|---|
| GPU | 1× L40S (46 GB), free since the reboot | |
| 4B servers | Base on 8003 and SFT on 8004, 0.42 GPU memory each, for the `core-test` evals | `GPUS=0 eval/serve.sh qwen3.5-4b 8003` |
| Warehouse LLM container | `agentic-warehouse-automation-llm-1` stopped to free the GPU | `docker start agentic-warehouse-automation-llm-1` once done |
| Agent worktree | `~/workspace/equity-research-agent-2314fd7`, detached at the baseline agent commit; `data/` and `.env` link to the main checkout | `git -C ~/workspace/equity-research-agent worktree remove ../equity-research-agent-2314fd7` when no longer needed |
| Training venv | `training/.venv` rebuilt locally 2026-12-09 (Unsloth 2026.12.3, TRL 1.15, torch 2.14 cu130) plus the agent's dependencies | `uv venv training/.venv` + pip install those and the agent's `pyproject.toml` dependencies |
| Other remote | Not used anymore; everything runs on this machine | |

## Done

| Date | What |
|---|---|
| 2026-12-09 | Synced `results/` and `training/data/` (no model weights) |
| 2026-12-09 | Baseline on `core` written to `distill_note.md` |
| 2026-12-09 | Rebuilt `core`/`core-test` on 4 teacher runs per task (3 tasks swapped in `core`, 2 in `core-test`) |
| 2026-12-09 | Freed the GPU, served the 4B and started the 4B top-up run |
| 2026-12-09 | Renamed this file to `distill_action_items.md` |
| 2026-12-09 | `distill_note.md`: level definitions written as sentences |
| 2026-12-09 | `distill_note.md`: added the `core-test` breakdown by mode |
| 2026-12-09 | Stopped the 4B top-up run (`core-4b-base-topup-2314fd7`) after about 45 of 600 runs: it would have taken hours, and the limit was 30 min. The 4B stays at k=2 on `core`; the partial results folder is unused |
| 2026-12-09 | Data analysis of `core` vs `core-test` (`training/analyze_core.py`); results and a draft cleanup funnel in `distill_note.md` |
| 2026-12-09 | Decided: at most 1 recovered tool error, weight toward gap, drop the 5 overlapping tasks |
| 2026-12-09 | Trace replay validated against the real call log (163/163 conversations identical) |
| 2026-12-09 | PC froze; reinstalled `sympy` in the venv (corrupted, broke `sentence_transformers`) |
| 2026-12-09 | Replay of all 1,097 passing `core` teacher runs finished; SFT set built with the cleanup rules |
| 2026-12-09 | Power estimate on `core-test` and paired bootstrap script (`training/stats.py`) |
| 2026-12-09 | Near-duplicate checks; dropped 3 SFT tasks near-identical to `core-test` questions |
| 2026-12-09 | Statistics: teacher vs 4B by mode/company with CIs, token weighting, label-noise audit of 30 runs |
| 2026-12-09 | Found the random segfaults come from faulty cores 0–15; rebuilt `training/.venv` pinned to 16–31 |
| 2026-12-09 | `core-test` baseline was killed at 63/800 when a wait task was stopped; restarted with `setsid` (resumed, 737 left). Launch long jobs with `setsid nohup ... & disown` |
| 2026-12-09 | Base and SFT 4B finished on `core-test` (800 runs each), scored and compared |
| 2026-12-09 | Per-company base vs SFT on `core-test` (`compare_runs.py`); RFT selection script; DPO pipeline dry-run and 3 fixes |
| 2026-12-09 | Triage of SFT on `core-test`: metric-name recovery, rate-limit retry loops, one injection, one forecast safety fail; research not under-searching |
| 2026-12-10 | Decided: skip RFT; final comparison base vs SFT vs SFT+DPO |
| 2026-12-10 | Built rejection-sampling DPO pairs (281) and queued their DPO run behind the teacher-fix one |
| 2026-12-10 | Teacher DPO pairs built and checked; dropped 124 argument-dropping pairs and restarted DPO training |
| 2026-12-10 | Eval servers at 0.40 GPU memory; RS-DPO training runs alongside the teacher-fix eval |
| 2026-12-10 | Dropped RS-DPO (no learning signal: margin ~0.03); not evaluated |
