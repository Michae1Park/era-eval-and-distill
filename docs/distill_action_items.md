# Distillation action items

Read this file first when picking up the work. Results go in [`distill_note.md`](distill_note.md).

## In progress

**SFT set from `core`: built.** `training/data/sft-core.jsonl` has 220 runs, 436 conversations (`training/select_sft.py`, funnel in `distill_note.md`). Built from replayed traces: `training/replay_traces.py` replays a run's traces through the agent at the baseline commit, and its telemetry writes `telemetry.db` for `build_sft.py`. Replay results in `results/replay-core-teacher/` (1,043 match, 53 mismatch, 1 error).

**Data and eval statistics (started 2026-12-09, finishing now: token weighting, label-noise audit, per-company and per-mode inference on `core`):** (1, done) power estimate for `core-test` and a paired bootstrap script, (2) token weighting, (3) label-noise audit of 30 kept runs, (4) per-company reporting (needs `core-test` runs), (5, done) near-duplicate trajectories with embeddings. Results go in `distill_note.md`.

## Decisions (2026-12-09)

- Allow at most 1 recovered tool error per run (injected errors not counted).
- Weight toward gap tasks and what the 4B finds hard, balanced across modes. About 20% easy runs as replay, covering safety categories.
- Drop the 5 `core` tasks whose question matches a `core-test` question (all easy).
- Also drop the 3 `core` tasks whose question is near-identical (embedding cosine ≥ 0.98) to a `core-test` question.

## Next

- (2) Token weighting: per-token loss lets investigate/research runs dominate; decide on per-conversation or per-turn normalisation.
- (3) Label-noise audit: read 30 kept runs from `sft-core.jsonl` and check answers against golds.
- (4) Run the 4B base on `core-test` with k ≥ 4, then per-company reporting.
- Train the 4B on `sft-core.jsonl`.

## Machine state

| What | State | How to restore |
|---|---|---|
| GPU | 1× L40S (46 GB), used by the 4B server | |
| 4B server | Qwen3.5-4B, vLLM 0.20.0, port 8003, still running | `GPUS=0 eval/serve.sh qwen3.5-4b 8003` |
| Warehouse LLM container | `agentic-warehouse-automation-llm-1` stopped to free the GPU | `docker start agentic-warehouse-automation-llm-1` once done |
| Agent worktree | `~/workspace/equity-research-agent-2314fd7`, detached at the baseline agent commit; `data/` and `.env` link to the main checkout | `git -C ~/workspace/equity-research-agent worktree remove ../equity-research-agent-2314fd7` when no longer needed |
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
