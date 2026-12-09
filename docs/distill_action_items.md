# Distillation action items

Read this file first when picking up the work. Results go in [`distill_note.md`](distill_note.md).

## In progress

**4B base: 2 more runs per task on `core` (k=2 now, k=4 after merging)**
- Started 2026-12-09 10:25 KST. ETA about 14:30–15:00 KST.
- Label `core-4b-base-topup-2314fd7`; results in `results/core-4b-base-topup-2314fd7/dev`; log at `/tmp/claude-1001/s/619344126517/scratchpad/run4b.log` (may be wiped on reboot)
- Command:
  ```bash
  uv run python eval/harness/run.py --label core-4b-base-topup-2314fd7 --split dev \
    --subset eval/bench/testcases/tasks/core.tsv --k 2 \
    --set agent_repo=../equity-research-agent-2314fd7 generation.model=openai:Qwen/Qwen3.5-4B generation.base_url=http://localhost:8003/v1
  ```
- If interrupted: restart the 4B server (below), then rerun the same command. It resumes from `traces.jsonl`.
- Next steps after it finishes:
  1. Score it: `uv run python eval/scoring/score.py results/core-4b-base-topup-2314fd7/dev`
  2. Check the pass rate against the first 4B run (0.655). This run uses a different vLLM install.
  3. Rebuild `core` with both 4B runs: `coreset.py --student results/dev-4b-base-2314fd7/dev results/core-4b-base-topup-2314fd7/dev`, with the same `--teacher` runs as before.
  4. Update `distill_note.md` so the 4B has k=4 and the levels are given as percentages.

## Next

- Teacher rollouts on `core` with the call log on, to build the SFT set. First check whether the existing teacher runs logged calls that can be reused.

## Machine state

| What | State | How to restore |
|---|---|---|
| GPU | 1× L40S (46 GB), used by the 4B server | |
| 4B server | Qwen3.5-4B, vLLM 0.20.0, port 8003 | `GPUS=0 eval/serve.sh qwen3.5-4b 8003` |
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
