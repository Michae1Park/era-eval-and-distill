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

**Base and SFT 4B on `core-test`, k=4, side by side (since 2026-12-09 16:35 KST):** two vLLM servers on the one GPU at 0.42 memory each, `--max-num-seqs 8`: base on port 8003, SFT (`training/runs/core-sft/merged`, served as `core-sft`) on 8004. Labels `core-test-4b-base-2314fd7` (resumed, 380 of 800 done) and `core-test-4b-sft-core-2314fd7`; logs `results/logs/core-test-4b-{base,sft}.log`, server logs `results/logs/serve-*-800{3,4}.log`. Launch every long job with `setsid nohup taskset -c 16-31 ... & disown`; rerunning resumes:
```bash
V=~/miniconda3/envs/vllm_py311/bin/vllm; A=(--dtype bfloat16 --gpu-memory-utilization 0.42 --max-model-len 32768 --max-num-seqs 8 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice)
CUDA_VISIBLE_DEVICES=0 taskset -c 16-31 $V serve Qwen/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B --port 8003 "${A[@]}"
CUDA_VISIBLE_DEVICES=0 taskset -c 16-31 $V serve training/runs/core-sft/merged --served-model-name core-sft --port 8004 "${A[@]}"
taskset -c 16-31 uv run python eval/harness/run.py --label <label> --split test --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 8 \
  --set agent_repo=../equity-research-agent-2314fd7 generation.model=openai:<Qwen/Qwen3.5-4B|core-sft> generation.base_url=http://localhost:<8003|8004>/v1
```
Then: `uv run python training/stats.py results/core-test-4b-base-2314fd7/test results/core-test-4b-sft-core-2314fd7/test`, by mode and company, into `distill_note.md`.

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
| Training venv | `training/.venv` rebuilt locally 2026-12-09 (Unsloth 2026.12.3, TRL 1.15, torch 2.14 cu130) | `uv venv training/.venv` + pip install those |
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
