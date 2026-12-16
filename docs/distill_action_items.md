# Distillation action items

Read this file first when picking up the work. Plan in [`distillation_plan.md`](distillation_plan.md), results in [`distill_note.md`](distill_note.md).

## In progress

**Temperature 0.5 and 0.8 runs done 2026-12-14 19:16** (all 400 runs each ok). pass@1 0.895 and 0.890, so the decline with temperature is gradual (0.905 → 0.873 at 1.0). Added to the README Analysis, Finding 6 and the notes. Nothing is running.

**Robustness runs done 2026-12-14 17:56** (`training/pipeline_robustness.sh`, 1 h 43 min, all runs ok). Results are in the README Analysis section and the notes. Nothing is running.

**Steps 11–12 done 2026-12-13 08:08:** refined teacher 0.925 on `core-test` vs teacher 0.904 (+0.021, CI 0.001–0.043) and refined 4B 0.905 (+0.020, CI 0.000–0.043); budget stops 31 → 8, tool calls −16%. Nothing is running; all planned steps are done.

**Teacher timeout rerun done 18:33:** 13/13 ok; teacher 0.904 (0.868–0.936) vs SFT 0.876 (+0.028, CI −0.006–0.063). Refined 4B 0.905 now matches the teacher, it does not beat it.

**Step 8 done 07:31:** refined 4B 0.905 on `core-test` vs SFT 0.876 (+0.029, CI −0.001–0.060) and teacher 0.889.

**Teacher on `core-test` (step 1b): done 04:41.** pass@1 0.889 vs SFT 0.876 (+0.013, CI −0.023–0.050); 13 timeouts.

**Teacher timeouts (2026-12-11 00:15):** 6 timeouts by 398/800 (5 research, 1 investigate; some runs went to 2,354 s and 3,720 s because a timeout only fires when the model call returns). The teacher baseline had 0 in 1,596 runs at 4 workers on 2 GPUs; here 16 workers share 1 GPU, so the ceiling would be biased low. Queued `training/pipeline_teacher_rerun_timeouts.sh` (log `results/logs/pipeline-teacher-rerun-timeouts.log`): waits for both other pipelines, drops the teacher's timeout runs (backup `traces.jsonl.with-timeouts`), reruns them at 4 workers, rescores. If the refinement pipeline dies and is relaunched, stop this one first so the two don't share the GPU.

## Resume after a freeze or reboot

1. Check what was running: `tail results/logs/pipeline-teacher-core-test.log results/logs/pipeline-refine-dpo.log`.
2. Free the GPU if anything is half-alive: `nvidia-smi`, then stop leftover `vllm serve` processes by PID.
3. If an eval was cut off: in its `traces.jsonl`, drop `"status": "timeout"` lines whose `seconds` exceed the mode limit (ask 900, research 1200, multi-turn 1800, investigate 2700) or that ended at the crash.
4. Relaunch, from the repo root (each skips what is finished; evals resume):
   - teacher eval not finished: `setsid nohup training/pipeline_teacher_core_test.sh >> results/logs/pipeline-teacher-core-test.log 2>&1 < /dev/null & disown`
   - then, or if it finished: `setsid nohup training/pipeline_refine_dpo.sh >> results/logs/pipeline-refine-dpo.log 2>&1 < /dev/null & disown`
   - efficiency RPO (steps 9–10 redone): `setsid nohup training/pipeline_efficiency_rpo.sh >> results/logs/pipeline-efficiency-rpo.log 2>&1 < /dev/null & disown`
   - teacher timeout rerun (waits for the above): `setsid nohup training/pipeline_teacher_rerun_timeouts.sh >> results/logs/pipeline-teacher-rerun-timeouts.log 2>&1 < /dev/null & disown`. If it already dropped the timeouts but did not finish, do not rerun its drop step on the new traces: check `traces.jsonl.with-timeouts` exists and just resume the eval.
   - steps 11–12 (wait for both): `setsid nohup training/pipeline_teacher_refine.sh >> results/logs/pipeline-teacher-refine.log 2>&1 < /dev/null & disown`. Skips a finished adapter, merge and AWQ. Delete a partial `training/runs/teacher-refine/merged` or `awq` folder first.
5. A training step killed mid-run restarts from scratch (no checkpoints): delete its partial `training/runs/<name>` folder first.

## Next (unattended, started 2026-12-10 21:30)

`training/pipeline_refine_dpo.sh`, log `results/logs/pipeline-refine-dpo.log`. Waits for the teacher eval, then runs plan steps 7–10 on its own; finished steps are skipped on a rerun (trained models are kept, evals resume).

| Step | What | Output |
|---|---|---|
| 7 | SFT from the SFT model on `refine-core-k8.jsonl`: LoRA r16, lr 1e-4, 2 epochs, max length 32k | `training/runs/core-refine` |
| 8 | Serve on 8005 (0.40); `core-test` k=4; stats vs SFT | `results/core-test-4b-refine-2314fd7` |
| 9a | Sample the refined model k=4 on `core` with telemetry | `results/core-4b-refine-k4-2314fd7` |
| 9a+ | Tasks with both passing and failing k=4 runs (`results/mixed-tasks-refine-k4.tsv`) get 28 more runs, to k=32, with telemetry | `results/core-4b-refine-k32-topup-2314fd7` |
| 9b | Branch-value pairs over both samples (`build_rs_dpo.py`: chosen branch pass rate ≥ 0.75, rejected ≤ 0.25, ≥ 3 runs on the two branches, ≤ 8 per task), then `filter_dpo.py` | `training/data/dpo-refine-filtered.jsonl` |
| 9c | RPO from the refined model (DPO + SFT loss on the chosen step, weight 1): β 0.1, lr 5e-6, up to 3 epochs; stops early once the 16-step mean preference loss, log(1 + e^−margin), is ≤ 0.3 and fell < 0.01 since the previous 16 steps | `training/runs/core-refine-dpo` |
| 10 | `core-test` k=4; stats vs refined and vs SFT | `results/core-test-4b-refine-dpo-2314fd7` |

- Branch-value pairs on SFT-4B's k=8 sample gave only ~23 pairs (~9 RPO steps), hence the k=32 top-up (step 9a+, ~1,300 runs, ~3 h).
- **Safeguards in the pipeline:** before the step 8 eval, `training/check_gpu_retrieval.py` runs 16 threads of embed + rerank on the GPU next to the served 4B; if it runs out of memory, retrieval falls back to CPU for every later step (decided once, so refined and RPO evals use the same device). After every eval and sample, runs that failed with a CUDA or out-of-memory error stop the pipeline before scoring. A server that does not come up within 20 min stops it. `core_report` and `stats` failures are logged, not fatal. `dpo.py` stops with a message if no pairs are usable.
- **Retrieval on GPU from step 8 on** (`--set device=cuda`): the embedder and reranker ran on CPU and were the bottleneck. Base and SFT `core-test` evals used CPU retrieval, so refined/RPO vs SFT also includes this change (numerics only; same models).
- Rough timing: teacher eval to ~02:00, step 7 ~1.5 h, each eval ~4–5 h, k=4 sampling ~2.7 h, top-up ~3 h, all faster with GPU retrieval (not measured yet): done by ~19:00 on 2026-12-11 at the latest.
- If a step was interrupted mid-eval, drop the cut-off runs (`"status": "timeout"` with seconds over the limit) before rescoring.
- After it finishes: write the results into `distill_note.md` (refined vs SFT, DPO vs refined, teacher ceiling).

## Queued after step 10: steps 11–12 (refined teacher)

`training/pipeline_teacher_refine.sh`, log `results/logs/pipeline-teacher-refine.log`, launched 2026-12-11 09:42. Waits for `pipeline_refine_dpo.sh` and `pipeline_teacher_rerun_timeouts.sh`.

| Step | What | Output |
|---|---|---|
| 11a | Memory probe: 1 QLoRA step on the 8 longest rows at max length 24k (all rows), else 16k (drops 14 replay rows, accepted); stops if neither fits | `training/runs/teacher-refine-probe-*` |
| 11b | QLoRA `Qwen/Qwen3.6-27B` on `refine-core-k8-qwen36.jsonl`: r16, lr 1e-4, 2 epochs (~10–13 h) | `training/runs/teacher-refine/adapter` |
| 11c | Merge into the bf16 base on CPU, shard by shard (~54 GB on disk) | `training/runs/teacher-refine/merged` |
| 11d | AWQ int4, teacher's recipe and chat template | `training/runs/teacher-refine/awq` |
| 12 | Serve on 8001 (0.92); `core-test` k=4 at 16 workers, drop timeouts, rerun at 4; stats vs teacher and vs refined 4B | `results/core-test-teacher-refine-2314fd7` |

- Prepared and checked: bf16 base downloaded (52 GB); llm-compressor env in `training/quant/.venv`; AWQ recipe matched to the teacher's config and smoke-tested on the 4B (served by vLLM, correct answer); merge matches Unsloth's on the refined 4B (max diff 0.002, bf16 rounding); all 1,424 teacher rows encode with the Qwen3.6 tokenizer.
- Disk: 161 GB free before the download; base 52 + merged 54 + AWQ ~17 leaves ~38 GB.
- Expected done: ~20 h after step 10 and the timeout rerun.

## Tests

Run before launching or changing a pipeline (CPU only, ~1 min):

```bash
cd training && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 taskset -c 16-31 .venv/bin/python -m pytest tests -q
```

`training/tests/` covers SFT encoding and collation, the refinement builder, the DPO filter, the branch-value pair builder (end to end on the SFT sample), RPO early stopping, and a preflight of `pipeline_refine_dpo.sh` (safeguards behave as intended, frozen eval files clean, agent clean, inputs present, no stale models or result folders, `--set` keys valid, flags accepted by each script, mixed-task list read back by the harness, k adds to 32, telemetry paths, stats and report commands).

## Key files

| What | Where |
|---|---|
| `core` / `core-test` task lists | `eval/bench/testcases/tasks/core.tsv`, `core-test.tsv` |
| SFT data (436 conversations) | `training/data/sft-core.jsonl` (`select_sft.py`) |
| SFT model | `training/runs/core-sft/merged` |
| SFT-4B k=8 sample on `core` (with telemetry) | `results/core-4b-sft-k8-2314fd7` |
| Refinement data (step 7) | `training/data/refine-core-k8.jsonl` (`build_refine.py`) |
| Teacher fixes | `training/data/dpo-core-k8.jsonl` (1,564), `dpo-core-k8-filtered.jsonl` (1,440; `filter_dpo.py` removes argument-dropping fixes); built by `build_dpo.py` |
| Teacher refinement data (step 11) | `training/data/refine-core-k8-qwen36.jsonl` (`retemplate_qwen36.py`) |
| Teacher refinement code | `training/pipeline_teacher_refine.sh`, `merge_lora.py`, `quant/quantize_awq.py`, `sft.py --load-in-4bit --no-merge` |
| Archive (old experiments, RPO/DPO and rejection-sampling DPO runs, old scripts) | `results/archive/`, `training/archive/` |

## Machine state

**CPU cores 0–15 are faulty: pin every process to 16–31 (`taskset -c 16-31`).** Unpinned processes segfault at random.

| What | State | How to restore |
|---|---|---|
| GPU | 1× L40S (46 GB); teacher on 8001 for the `core-test` eval | |
| Warehouse LLM container | `agentic-warehouse-automation-llm-1` stopped to free the GPU | `docker start agentic-warehouse-automation-llm-1` once done |
| Agent worktree | `~/workspace/equity-research-agent-2314fd7`, detached at the baseline agent commit; `data/` and `.env` link to the main checkout | `git -C ~/workspace/equity-research-agent worktree remove ../equity-research-agent-2314fd7` when no longer needed |
| Training venv | `training/.venv` (Unsloth 2026.12.3, TRL 1.15, torch 2.14 cu130) plus the agent's dependencies | `uv venv training/.venv` + pip install those and the agent's `pyproject.toml` dependencies |

## Lessons

- Launch long jobs with `setsid nohup ... < /dev/null & disown`; stop them by PID (`pkill -f` matches the calling shell).
- A retrieval out-of-memory error is not caught by the agent's tools: it becomes a failed run and lowers the score instead of crashing. With the teacher on the GPU, 16 concurrent reranks ran out of memory in ~5 GB.
- Unpinned Python can segfault (cores 0–15): every Python call in a pipeline goes through `taskset -c 16-31`, including inline `python3 -` checks.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is needed: ROS on `PYTHONPATH` registers pytest plugins that fail to import.
- Never commit changes under `eval/` or tracked `training/data/` while an eval runs: `run.py` refuses dirty frozen files and a resume rejects a changed eval stamp.
- vLLM reserves KV cache up to `--gpu-memory-utilization`: the 4B needs ~9 GB, so 0.40 leaves room to train alongside an eval.
- AWQ of the 27B on this machine: 128 calibration samples fit the GPU; RAM bottoms out at ~5 GB available with swap full, and the int4 output needs ~20 GB of free disk.
- Never `pkill -f <script name>` from the Bash tool: the tool's own shell command line contains the name and is killed too. Kill by PID.
- `build_dpo.py` runs 4 threads × 3 samples against the teacher: ~13 h for 3,618 bad steps. Raise the threads for the next round.
- The `attempt to write a readonly database` errors during `build_dpo.py` are harmless (telemetry write to the main checkout).

## Done

| Date | What |
|---|---|
| 2026-12-16 | README evaluation setup: "does not cover" list removed (answer quality not measured, evaluation run times not comparable), fold summary reverted to "Agent, run settings and scoring" (no results changed) |
| 2026-12-16 | README evaluation setup revised: lead claim, Setting/Value header, runs split into runs, sampling and limits, reproducibility as its own row, answer quality and run times moved to a "does not cover" list (no results changed) |
| 2026-12-16 | README: sentence under the overlap table removed (it said the 5 matching and 3 near-identical core tasks were dropped from SFT but remain in the teacher-fix and refinement data). The README no longer mentions that the 8 tasks stay in the fix and refinement data (no results changed) |
| 2026-12-16 | README: overlap block reframed (test shows generalization to unseen tasks, not new companies or question styles) with measured overlap and a sentence on what was acted on (8 core tasks dropped from SFT only, still in teacher-fix and refinement data). Pipeline table Data cells simplified to counts and tasks (436 conversations from 137 tasks, 1,439 fixes from 170 tasks, 988 fix steps from 159 tasks). Fixed my earlier "436 runs" error (436 are conversations from 220 runs) (no results changed) |
| 2026-12-16 | README tasks and data revised: lead claim, splits table with "Selected from" column, task facts as bullets, mode counts in the mode table, overlap as a table. Corrected the earlier "219 in total" to 227 (union of 137 SFT tasks and 170 fix tasks, 80 in both). The 219 was the refinement file task count (no results changed) |
| 2026-12-16 | README tasks and data: line under the splits table says 137 core tasks gave passing teacher runs, 170 gave teacher fixes, 219 in total (no results changed) |
| 2026-12-16 | README pipeline: Teacher fixes data cell says 8 student runs on each of the 300 core tasks, giving 1,440 fixes on 170 tasks (checked: 2,400 runs over 300 tasks, 1,439 filtered fixes over 170 tasks) (no results changed) |
| 2026-12-16 | README pipeline: Refinement data cell says "436 SFT runs" for consistency, Teacher fixes settings cell set to None (it repeated the data cell) (no results changed) |
| 2026-12-16 | README pipeline: SFT data cell now says 436 cleaned passing teacher runs from 137 of the 300 core tasks (no results changed) |
| 2026-12-16 | README pipeline: Refinement data cell now explains the 436 replay conversations (SFT data mixed back in to keep what SFT taught) (no results changed) |
| 2026-12-16 | README: 27B calibration-sample note removed from the pipeline fold. The 128 against 384 calibration samples (recipe value did not fit on one GPU) is no longer explained in the README (no results changed) |
| 2026-12-16 | README: discarded-variants table removed from the pipeline fold (the discarded preference variants and their results are no longer listed in the README) (no results changed) |
| 2026-12-16 | README pipeline table split into stage, what it does, data and settings columns, discarded variants as a separate table (no results changed) |
| 2026-12-16 | README Setup and method polished: descriptive fold summaries, overlap paragraph as bullets, "Timeouts" row renamed "Run times", discarded variants merged into one pipeline row, 27B quantization caveat kept in the pipeline row (no results changed) |
| 2026-12-16 | README Limitations: never-solved bullet shortened (no results changed) |
| 2026-12-16 | README: closing "described next" line under Limitations removed (no results changed) |
| 2026-12-16 | README Limitations cut to six bullets in two groups: forecast-evaluation, one-GPU speed and 27B quantization bullets removed (already covered in Cost and latency and the Pipeline row), generalization bullets merged, preference-training bullet moved under how results were measured (no results changed) |
| 2026-12-16 | README Limitations grouped under three labels (what the evidence covers, how results were measured, training choices) and tightened (no results changed) |
| 2026-12-16 | README Findings section removed (it repeated the Overview key findings), discarded preference variants moved to the Pipeline fold, Limitations closing line reworded (no results changed) |
| 2026-12-16 | README Analysis cut to three sections (which differences are real, where the models fail, do the conclusions depend on the scoring rule, the company or the sampling settings). Reliability section and `analysis-reliability.svg` removed (never-solved caveat moved to Limitations), robustness merged into the sensitivity section with a shorter table, company table replaced by its bullets, reliability chart code removed from `training/analysis_charts.py` (no results changed) |
| 2026-12-16 | README speed fold: R² explained as a comparison of token-based prediction error with average-prediction error, in its own labelled paragraph (no results changed) |
| 2026-12-16 | README speed fold: regression table shows point estimates only (confidence intervals dropped, output rates rounded to whole seconds), input and output tokens defined in the lead-in. `training/analysis.py` regression_table and proxy_table still print the older versions (no results changed) |
| 2026-12-16 | README speed fold polished: setup merged into one paragraph, regression table cut to rates and R² (fixed seconds and input-output correlation dropped), generation share stated as roughly four fifths (no results changed) |
| 2026-12-16 | Estimated compute proxy removed from the README, chart and report script (it overstated the 4B advantage, 6.9× compute against 4.4× time). Overview and Cost and latency now report measured latency and runs per hour only, chart is now pass@1 against median latency (`docs/images/pass-vs-latency.svg`), "Does the cost estimate hold" analysis dropped and its regression table moved into the speed fold. `final_report.py --cost` and `--glance` no longer print compute (no results changed) |
| 2026-12-16 | README Analysis intro no longer quotes the 288 benchmark runs, cost-estimate fold names the speed benchmark as its source (no results changed) |
| 2026-12-16 | README Analysis trimmed from 8 to 6 subsections: noise merged into "Which differences are real" (power table dropped), "Where the gains come from" cut (Investigate-share sentence moved to By task type), reliability, failure, company, robustness and cost tables and bullets trimmed, cost-estimate fold intro gives the reason for the overstated advantage (no results changed) |
| 2026-12-16 | README Efficiency and reliability: one merged table with mean labels, glossary links for budget stops and adversarial fails, DPO+NLL adversarial rise stated (preference-pair training data had no adversarial cases), glossary adversarial entry extended (no results changed) |
| 2026-12-16 | README cost fold rewritten as three labelled paragraphs (measured end to end, calculated compute, where the time goes), energy and monetary-cost sentences, the subset note and the overstated-advantage clause removed (no results changed) |
| 2026-12-16 | README Cost and latency: DPO+NLL bullet explains the missing speed gain (more output tokens per run on the 24 benchmark tasks, difference within noise). Paired bootstrap on the 24 tasks, 4B refined vs DPO+NLL: seconds +2.9 (−3.5 to +9.0), output tokens +109 (−127 to +315), tool calls −0.19 (−0.92 to +0.50). Not in the README |
| 2026-12-16 | README Cost and latency: obvious model-size bullet removed, per-token rates moved into the fold (no results changed) |
| 2026-12-16 | README Cost and latency: speed bullet split into three, one idea each (no results changed) |
| 2026-12-16 | README: Cost and latency reduced to one bullet on work per run versus inference speed, fold notes the 24-task subset, overview names the refined 27B model as the baseline for 4× and 17%. Benchmark check: DPO+NLL wrote more output tokens than 4B refined on the 24 tasks, 4B SFT did more calls (no results changed) |
| 2026-12-16 | README Results reordered by importance (overall quality, cost and latency, efficiency and reliability, by task type), By task type reduced to the table with task counts and a one-line noise note (no results changed) |
| 2026-12-16 | README: nested folds removed (variance decomposition and run-time regression now sit inline in their Analysis folds), one fold level only (no results changed) |
| 2026-12-16 | README: "Show" dropped from all fold summaries (no results changed) |
| 2026-12-16 | README Results subsections after Overall quality rewritten so each answers its own question (By task type, Efficiency and reliability) and duplicate SFT and token statements removed from Cost and latency (no results changed) |
| 2026-12-16 | README tasks and data revised: lead claim, splits table with "Selected from" column, task facts as bullets, mode counts in the mode table, overlap as a table. Corrected the earlier "219 in total" to 227 (union of 137 SFT tasks and 170 fix tasks, 80 in both). The 219 was the refinement file task count (no results changed) |
| 2026-12-16 | README tasks and data: line under the splits table says 137 core tasks gave passing teacher runs, 170 gave teacher fixes, 219 in total (no results changed) |
| 2026-12-16 | README pipeline: Teacher fixes data cell says 8 student runs on each of the 300 core tasks, giving 1,440 fixes on 170 tasks (checked: 2,400 runs over 300 tasks, 1,439 filtered fixes over 170 tasks) (no results changed) |
| 2026-12-16 | README pipeline: Refinement data cell says "436 SFT runs" for consistency, Teacher fixes settings cell set to None (it repeated the data cell) (no results changed) |
| 2026-12-16 | README pipeline: SFT data cell now says 436 cleaned passing teacher runs from 137 of the 300 core tasks (no results changed) |
| 2026-12-16 | README pipeline: Refinement data cell now explains the 436 replay conversations (SFT data mixed back in to keep what SFT taught) (no results changed) |
| 2026-12-16 | README: 27B calibration-sample note removed from the pipeline fold. The 128 against 384 calibration samples (recipe value did not fit on one GPU) is no longer explained in the README (no results changed) |
| 2026-12-16 | README: discarded-variants table removed from the pipeline fold (the discarded preference variants and their results are no longer listed in the README) (no results changed) |
| 2026-12-16 | README pipeline table split into stage, what it does, data and settings columns, discarded variants as a separate table (no results changed) |
| 2026-12-16 | README Setup and method polished: descriptive fold summaries, overlap paragraph as bullets, "Timeouts" row renamed "Run times", discarded variants merged into one pipeline row, 27B quantization caveat kept in the pipeline row (no results changed) |
| 2026-12-16 | README Limitations: never-solved bullet shortened (no results changed) |
| 2026-12-16 | README: closing "described next" line under Limitations removed (no results changed) |
| 2026-12-16 | README Limitations cut to six bullets in two groups: forecast-evaluation, one-GPU speed and 27B quantization bullets removed (already covered in Cost and latency and the Pipeline row), generalization bullets merged, preference-training bullet moved under how results were measured (no results changed) |
| 2026-12-16 | README Limitations grouped under three labels (what the evidence covers, how results were measured, training choices) and tightened (no results changed) |
| 2026-12-16 | README Findings section removed (it repeated the Overview key findings), discarded preference variants moved to the Pipeline fold, Limitations closing line reworded (no results changed) |
| 2026-12-16 | README Analysis cut to three sections (which differences are real, where the models fail, do the conclusions depend on the scoring rule, the company or the sampling settings). Reliability section and `analysis-reliability.svg` removed (never-solved caveat moved to Limitations), robustness merged into the sensitivity section with a shorter table, company table replaced by its bullets, reliability chart code removed from `training/analysis_charts.py` (no results changed) |
| 2026-12-16 | README speed fold: R² explained as a comparison of token-based prediction error with average-prediction error, in its own labelled paragraph (no results changed) |
| 2026-12-16 | README speed fold: regression table shows point estimates only (confidence intervals dropped, output rates rounded to whole seconds), input and output tokens defined in the lead-in. `training/analysis.py` regression_table and proxy_table still print the older versions (no results changed) |
| 2026-12-16 | README speed fold polished: setup merged into one paragraph, regression table cut to rates and R² (fixed seconds and input-output correlation dropped), generation share stated as roughly four fifths (no results changed) |
| 2026-12-16 | Estimated compute proxy removed from the README, chart and report script (it overstated the 4B advantage, 6.9× compute against 4.4× time). Overview and Cost and latency now report measured latency and runs per hour only, chart is now pass@1 against median latency (`docs/images/pass-vs-latency.svg`), "Does the cost estimate hold" analysis dropped and its regression table moved into the speed fold. `final_report.py --cost` and `--glance` no longer print compute (no results changed) |
| 2026-12-16 | README Analysis intro no longer quotes the 288 benchmark runs, cost-estimate fold names the speed benchmark as its source (no results changed) |
| 2026-12-16 | README Analysis trimmed from 8 to 6 subsections: noise merged into "Which differences are real" (power table dropped), "Where the gains come from" cut (Investigate-share sentence moved to By task type), reliability, failure, company, robustness and cost tables and bullets trimmed, cost-estimate fold intro gives the reason for the overstated advantage (no results changed) |
| 2026-12-16 | README Efficiency and reliability: one merged table with mean labels, glossary links for budget stops and adversarial fails, DPO+NLL adversarial rise stated (preference-pair training data had no adversarial cases), glossary adversarial entry extended (no results changed) |
| 2026-12-16 | README cost fold rewritten as three labelled paragraphs (measured end to end, calculated compute, where the time goes), energy and monetary-cost sentences, the subset note and the overstated-advantage clause removed (no results changed) |
| 2026-12-16 | README Cost and latency: DPO+NLL bullet explains the missing speed gain (more output tokens per run on the 24 benchmark tasks, difference within noise). Paired bootstrap on the 24 tasks, 4B refined vs DPO+NLL: seconds +2.9 (−3.5 to +9.0), output tokens +109 (−127 to +315), tool calls −0.19 (−0.92 to +0.50). Not in the README |
| 2026-12-16 | README Cost and latency: obvious model-size bullet removed, per-token rates moved into the fold (no results changed) |
| 2026-12-16 | README Cost and latency: speed bullet split into three, one idea each (no results changed) |
| 2026-12-16 | README: Cost and latency reduced to one bullet on work per run versus inference speed, fold notes the 24-task subset, overview names the refined 27B model as the baseline for 4× and 17%. Benchmark check: DPO+NLL wrote more output tokens than 4B refined on the 24 tasks, 4B SFT did more calls (no results changed) |
| 2026-12-16 | README Results reordered by importance (overall quality, cost and latency, efficiency and reliability, by task type), By task type reduced to the table with task counts and a one-line noise note (no results changed) |
| 2026-12-16 | README: nested folds removed (variance decomposition and run-time regression now sit inline in their Analysis folds), one fold level only (no results changed) |
| 2026-12-16 | README: "Show" dropped from the Overall quality fold summary (no results changed) |
| 2026-12-16 | README Overall quality fold: pass definition first, interval steps labelled, pass^4 interval noted, resampling reason labelled, redundant sentence removed (no results changed) |
| 2026-12-16 | README glossary: "This README uses k = 4" removed from the pass@k and pass^k rows (no results changed) |
| 2026-12-16 | README glossary: pass@1, pass@k and pass^k defined as probabilities with the estimator named second (no results changed) |
| 2026-12-16 | README glossary: separate rows for pass@1, pass@k and pass^k, run/k row shortened (no results changed) |
| 2026-12-16 | README: metric definitions removed from Overall quality (glossary holds them), pass@1 and pass@4 table labels linked to the glossary, pass^4 glossary entry notes why consistency matters (no results changed) |
| 2026-12-16 | README: Overall quality metric bullets and interval fold polished (no results changed) |
| 2026-12-16 | README folded content tightened: noise section leads with claims before method, paired-test, scoring-rule and robustness set-up paragraphs shortened, overlap paragraph leads with its conclusion (no results changed) |
| 2026-12-16 | README presentation pass on everything after the Overview: claim-first lead lines for Overall quality, By task type, Efficiency and Cost sections, interval method and cost-measurement detail folded, Analysis intro shortened, findings 1, 4 and 6 trimmed (no results changed) |
| 2026-12-16 | README: links added from the key findings and findings to the non-inferiority, DPO+NLL adjusted p-value, reported pass rule and grounded-claims analysis; non-inferiority sentence reworded (no results changed) |
| 2026-12-16 | README: speed-benchmark wording simplified (worker and timeout story and the 48-run noise caveat removed from the overview, cost section, limitations and setup table), pass@1 stated as the average over 800 runs (no results changed) |
| 2026-12-16 | README: Setup and method subsections folded, Glossary promoted to its own top-level section before Reproducing (no results changed) |
| 2026-12-15 | README restructure (no results changed): header HTML fixed, pipeline diagram moved into the overview, step 4 shortened, gains table separator fixed, duplicate tool-call and token rows removed from the cost table, Holm linked to the glossary. Key findings added under the main table (4B refined as subject, 27B refined as baseline), analysis subsections folded with one-line headlines, findings 3 and 7 shortened, glossary links for pass^4, ICC, non-inferiority and QLoRA. Pending: Overall quality rewrite |
| 2026-12-14 | Robustness of the refined 4B on `core-test` (no training): 4B prompt set 0.905 (difference +0.000, CI −0.020 to +0.020), temperature 0.0 0.880 (−0.025), temperature 1.0 0.873 (−0.033, Holm-adjusted p 0.074), pass^2 −0.073 at 1.0, adversarial fails about 11–12% vs 5.5%. Not tested: paraphrases, new companies (needs retraining), DPO+NLL |; temperatures 0.5 and 0.8 added (0.895, 0.890; Holm over five comparisons, none significant)
| 2026-12-14 | Adversarial failures by attack type added to the analysis (existing runs, all six models): injection almost never succeeds (1 of 60 runs for 4B base and DPO+NLL), failures sit in false-premise tasks (8 tasks), DPO+NLL's 9 → 14 is all false premise, refinement raises false-premise fails in both sizes (4B 5 → 7, 27B 3 → 9) |
| 2026-12-14 | Statistical analysis added (`training/analysis.py`, `training/analysis_charts.py`): variance decomposition and power, paired tests with Holm adjustment, non-inferiority, reliability, mode decomposition, failure taxonomy, scoring-rule and per-company sensitivity, cost-proxy check. Only SFT over base survives the adjustment. 4B vs 27B parity holds only under the reported pass rule (grounded-claims rule: 4B refined 0.041 below 27B base). README pass definition corrected (outcome checks only) |
| 2026-12-14 | Base 4B prompt-set control done on `core-test` (`training/pipeline_prompt_ablation.sh`): pass@1 0.750 vs 0.728 with the default prompt set, paired +0.023 (−0.004 to +0.049); SFT over the control +0.126. README prompt-set row and limitation updated |
| 2026-12-14 | Cost and latency benchmark done (`training/bench_cost.sh`, 24 `core-test` tasks × 2 runs, 8 workers, each model alone on the GPU; runs/h and latency measured; energy was sampled but dropped from the README because it depends on the machine; the README reports parameters, tokens, calls and an estimated compute instead): refined 4B 425 runs/h vs refined teacher 105. README rewritten around the results with the table and chart (`training/final_report.py`, `training/cost_chart.py`) |
| 2026-12-13 | Step 12 done 08:08: refined teacher 0.925 (ask 0.962, investigate 0.767, multi-turn 0.981, research 0.925); 2 timeouts rerun ok; safety fails 1; adversarial fails 10 of 164 |
| 2026-12-13 | Step 11d done 02:24: AWQ int4 saved (20 GB, 128 calibration samples) after a full-disk failure (freed the partial output and the pip cache); step 12 eval started |
| 2026-12-13 | Step 11d AWQ fixed and running: calibration tool-call arguments parsed to dicts (Qwen3.6 template); 384 samples ran out of GPU memory, CPU offload ran out of RAM (watcher stopped it), so calibration uses **128 samples** (rest of the teacher's recipe unchanged) |
| 2026-12-12 | Step 11b done 23:41: teacher QLoRA at 24k, all 1,424 rows kept, 356 steps in 9 h 06 min (~92 s/step), mean loss 0.029 (4B step 7: 0.048); 11c merge running |
| 2026-12-12 | Steps 11–12 relaunched with a RAM watcher; overhaul files copied from another machine are git-ignored on this branch |
| 2026-12-11 | Teacher timeout rerun: 13/13 ok, teacher `core-test` 0.904 (ask 0.967, investigate 0.675, multi-turn 0.952, research 0.901); 5 safety fails. PC froze at 18:34 in step 11a |
| 2026-12-09 | `core` / `core-test` built; teacher and 4B baselines on `core`; data analysis and cleanup rules |
| 2026-12-09 | SFT set (436 conversations) from replayed teacher traces; SFT trained (LoRA r16, 2 epochs, 28 min) |
| 2026-12-09 | 4B base and SFT on `core-test`: 0.728 → 0.876 |
| 2026-12-10 | SFT-4B k=8 on `core` (0.886); 1,440 teacher fixes built and checked |
| 2026-12-10 | DPO (with SFT term) on the teacher fixes: tripled budget stops; eval stopped at 336/800 and archived |
| 2026-12-10 | Rejection-sampling DPO from SFT-4B: no learning signal (margin ~0.03); archived without eval |
| 2026-12-11 | Decision: adversarial drift after RPO is recorded as a finding and future work (include adversarial cases in the preference set); no fix now, continue to step 12 |
| 2026-12-11 | RPO B on `core-test`: 0.900 vs refined 0.905 (−0.005, CI −0.026–0.019); calls 4.50 → 4.13 (ask −11%, investigate −21%), tokens −6%, budget stops 38 → 34; adversarial fails 9 → 14. Teacher timeout rerun started |
| 2026-12-11 | RPO A on `core-test`: 0.894 vs refined 0.905 (−0.011, CI −0.040–0.019); no efficiency gain overall (calls 4.50 → 4.42, budget stops 38 → 40); investigate +0.075. Eval B running |
| 2026-12-11 | Efficiency RPO B trained: margin 0.88, accuracy 0.98, loss 0.654, no early stop. Eval A running (GPU retrieval check passed), then eval B |
| 2026-12-11 | Efficiency RPO A trained: margin 1.66, pair accuracy 0.98, loss 0.594, no early stop; B training |
| 2026-12-11 | Efficiency RPO at lr 5e-6 reached margin 0.07 in 42 steps; its eval stopped at 167 runs and archived (`*-lr5e-6`). Retraining two variants, A lr 5e-5 ×3 epochs and B lr 5e-6 ×12 epochs, each evaluated; 99 tests passing |
| 2026-12-11 | Efficiency RPO restarted with calls-only pairs (117; 82 answer-chosen pairs dropped so it does not learn to stop early); first build archived as `dpo-refine-eff-with-answers*`; 98 tests passing |
| 2026-12-11 | Correctness RPO dropped (45 pairs, margin 0.05); its eval stopped at 60 runs and archived with its model and pairs (`*-branch`). Step 9 redone as efficiency RPO (199 pairs), no SFT-only ablation; teacher jobs requeued behind it; 96 tests passing |
| 2026-12-11 | Step 9: 35 mixed tasks, 45 branch-value pairs, RPO 18 steps with margin 0.05 (barely trained); step 10 running |
| 2026-12-11 | Agent version marked in `equity-research-agent`: branch `distill`, tag `distill-v1` at `2314fd7` (local, not pushed); all models ran with prompt set `27b` |
| 2026-12-11 | Decision: if step 11 trains at 16k, drop the 14 rows that do not fit (all replay, 5.4% of targets); no 4B rerun, finished steps are frozen. Real per-call contexts: `core-test` max 22.6k, never over 24k; serving stays at 32k |
| 2026-12-11 | Queued steps 11–12: refined teacher (QLoRA 27B on the same data, AWQ with the teacher's recipe, same eval protocol); 87 tests passing |
| 2026-12-11 | Step 8: refined 4B 0.905 vs SFT 0.876; step 9a sampling |
| 2026-12-11 | Step 7 done (loss 0.048); step 8 running with GPU retrieval |
| 2026-12-11 | Teacher `core-test` done: 0.889 (SFT 0.876); step 7 started |
| 2026-12-11 | Teacher `core-test` timeouts at 16 workers on 1 GPU; queued a rerun at 4 workers after steps 7–10 |
| 2026-12-10 | Second bug pass: GPU retrieval check with CPU fallback, GPU-error guard on traces, server start timeout, non-fatal reports, no-pairs guard (72 tests passing) |
| 2026-12-10 | Unit tests for the steps 7–10 code (65 passing); fixed `sft.py` to tokenize prompt and completion separately; pair builder now skips pairs whose prompt is not a prefix of the rendered step |
| 2026-12-10 | Speed-ups: step 9a samples k=4 (mixed tasks then topped up to k=32); retrieval on GPU from step 8 on |
| 2026-12-10 | Added a k=32 top-up on the mixed tasks before building pairs |
| 2026-12-10 | Step 9c is RPO (SFT term weight 1), not plain DPO; early stop on the preference part of the loss (16-step mean ≤ 0.3 and flat); pairs switched to branch value (alternatives noted in the plan) |
| 2026-12-10 | New plan (refinement on teacher fixes, then on-policy DPO); old experiments archived; teacher `core-test` eval started |
