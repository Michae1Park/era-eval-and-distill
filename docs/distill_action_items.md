# Distillation action items

Read this file first when picking up the work. Results go in [`distill_note.md`](distill_note.md).

## In progress

**Rebuild SFT conversations from traces.** Replays the agent's message construction (system prompt, tool schemas, history) at the baseline commit from `traces.jsonl`. Validate on `sft-quick-teacher-k4` against its `telemetry.db` first, then build for `core`.

## Decisions (2026-12-09)

- Allow at most 1 recovered tool error per run (injected errors not counted).
- Weight toward gap tasks and what the 4B finds hard, balanced across modes. About 20% easy runs as replay, covering safety categories.
- Drop the 5 `core` tasks whose question matches a `core-test` question (all easy).

## Next

- Rebuild SFT conversations from `traces.jsonl` (the core teacher runs have no `telemetry.db`). Validate first on `sft-quick-teacher-k4`, which has both traces and a call log: rebuild from its traces and diff against its `telemetry.db`.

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
