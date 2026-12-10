# Action items

> **Answers:** Where are we now? Current state, next tasks, decisions and done log. Read this first when resuming.

Working log for picking up where we left off. Read this first when resuming. The high-level TODO list is [`plan.md`](plan.md); tick it when a step finishes. Methods are in [`evaluation.md`](evaluation.md) and [`distillation_plan.md`](distillation_plan.md), numbers in [`results.md`](results.md).

## Current state (2026-12-07)

| Item | State |
|---|---|
| Eval | Frozen at tag `eval-v1.9`: ERA-Bench 1.1.0 `16a69bd8ac32e822` (dev 530, test 539, train 1,262; every dev/test task Claude-verified), harness (temperature 0.2, no thinking) and rule scoring, guarded by `eval/freeze.py`. Judge not frozen. Earlier runs are preliminary |
| Quick sets | `tasks/quick.tsv` (33, tuned on) and `tasks/quick2.tsv` (32, disjoint, held out). Rule-scored only, no-model passes excluded, ~15 min each at k=1 |
| Teacher | Qwen3.6-27B INT4 (`cyankiwi/Qwen3.6-27B-AWQ-INT4`), `eval/serve.sh qwen3.6-27b-int4 8001`, TP=2 on GPUs 0,1 |
| Teacher agent | `ff05b3d`, now on `dev`: quick 0.970, quick2 0.969 (orig. agent `894ed42`: quick 0.697) |
| Student | Qwen3.5-4B bf16, `eval/serve.sh qwen3.5-4b 8003` on GPU 2 (judge stopped to free it; restart script in the session scratchpad `judge-serve.sh`). GPU 2 alternates between serving the student (vLLM, ~13 GB) and training it (~13 GB); the teacher stays on GPUs 0,1 |
| Training | `training/.venv` (Unsloth 2026.12.3, TRL 1.15, torch 2.14 cu130); `build_sft.py`, `sft.py`, `build_dpo.py`, `dpo.py`. Rollouts for training run with `ERA_TELEMETRY=1 ERA_TELEMETRY_DB=results/<label>/telemetry.db` so the exact model calls are logged. Runs and data in `training/runs/`, `training/data/` (untracked) |
| Eval repo branches | Working on local `distill` (branched from `dev` at `6f00a91`). Fast-forward `main` to `dev`, push `main`, `distill` and the tags: pending the user's go |
| Prompt sets | Agent `2314fd7`: `prompts/27b` (teacher, default) and `prompts/4b` (starts as a copy), picked by `agent.prompt_set`; byte-identical rendering checked |
| Agent branches | Local `dev` (`2314fd7`, tracks `origin/dev`, ahead 10, not pushed) holds the whole tuned teacher; the `iterate/*` branches and worktrees were removed. Final eval results go on `dev`, then PR `dev` → `main`, tag `v1.0.0`, close the repo |

## Next up

- [x] 4B on the teacher harness, untuned (arm A): quick 0.848, quick2 0.719; no-model control 6/33 and 9/32
- [ ] Add `agent.prompt_set: 27b` to `eval/harness/config.yaml` (after the running jobs), tag `eval-v1.10`
- [ ] (Postponed until after distillation) Tune the 4B (arm B, time-boxed ~1 day): `prompts/4b`, sampling, loop budgets (`max_calls`, `max_turns`, `max_tokens`), `result_chars`/context cap. Tune on quick, confirm on quick2, k=2-4. Harness, tools, scorer frozen; no thinking mode
- [ ] Gap check: if tuned 4B is still > ~10 pts behind the teacher on both quick sets (and full dev), distill
- [ ] **Running:** teacher full dev k=4 (`full-dev-teacher-2314fd7`, ~16 h from ~18:50), then no-model control on full dev (`full-dev-control-2314fd7`); cluster failures by cause, rebuild the quick set from them
- [ ] Teacher test k=4: cancelled by the user for now; full dev only. Test stays untouched until decided
- [ ] Agent README: evaluation section (full dev results, link to this repo's `distill` branch) only after all results are in; then PR `dev` → `main`, tag `v1.0.0`
- [ ] Rerun the no-model control on full dev after any tool or harness change
- [ ] Judge: freeze it, calibrate (κ vs human labels), run on the full-dev teacher run; judge-only tasks are never measured by the quick sets

- [x] Core sets: `core` 300 (dev, by teacher-4B gap) and `core-test` 200 (test, mirrored mix); quick sets are validation ([bench](bench.md#splits-and-eval-sets)). Rebuild `core` once `dev-4b-base-2314fd7` finishes (its `pending` tasks get levels)
- [ ] Teacher rollouts on `core` (n=2, call log on)
- [x] SFT feasibility (train and test on the quick set): 4B + LoRA quick 0.909, held-out quick2 0.875 (untrained 0.719, teacher 0.969); see results §4
- [ ] Tighten the rejection filter for the real SFT set: also require no tool errors (except recovering from injected ones), no forced answer, required tools present; judge for text tasks; cap rollouts per prompt
- [ ] Leakage check train vs dev/test, then teacher rollouts on train (n=2, call log on)
- [ ] Raise the training length limit or handle the >16k conversations (6% dropped in the feasibility set)
- [x] DPO feasibility on the quick set, on top of the SFT adapter: quick2 k=4 pass@1 0.812 → 0.875, safety fails 4 → 2, error steps −16%, runs with tool errors 37 → 40 (new calculator `expression` loops); one seed, gain from 4 tasks; see results §4b
- [ ] DPO pairs for recovery: pair the step *after* a tool error (read the hint, change the call) and stop-after-`budget_exhausted`, not only the bad step itself
- [x] Chat-template bool/null check: `False`/`True`/`None` in 144/163 SFT rows and 30 DPO completions; vLLM `qwen3_coder` reads them correctly, no format errors. Normalising optional (text match with the teacher only)
- [ ] After full-train SFT: cluster full-dev failures. Mostly loops and recovery → on-policy distillation first (DPO as the alternative arm); spread-out errors → stop at SFT or student rejection sampling; ≥ 95% of teacher pass@1 recovered → skip preference training

## Later

- [ ] Teacher rollouts on train with `prompts/27b`, rejection-sample with rule checks, log rejection rates and distribution, SFT the 4B (arm C trains and evaluates on the teacher's prompts)
- [ ] On-policy rollouts from SFT, pair verified wins with real failures, DPO
- [ ] Option: on-policy distillation (student rolls out, the served teacher scores each student token via prompt log-probs; per-token loss = teacher − student log-prob). Feasible: tokenizers identical, teacher never reloads, student alternates serve/train on GPU 2 (~2 min swap per ~55 min round, < 5% overhead). Needs a custom loss (~1 day); TRL `GKDTrainer` wants the teacher in-process
- [ ] Option: logit distillation off-policy (teacher top-k log-probs during rollouts) as a cheap upgrade to SFT; does not fix recovery from the student's own mistakes
- [ ] Report arms A (4B untuned), B (4B tuned), C (4B distilled) vs teacher; claim needs C > B
- [ ] Multi-seed eval (3 seeds × k=4) on base, SFT, SFT + DPO, teacher
- [ ] Distribution-shift analysis across checkpoints (tool-call mix, calls per run, step cost, failure buckets, format errors, over/under-abstention, held-out companies)
- [ ] Success vs. latency and cost; write-up
- [ ] Harness ideas parked until full dev shows the need: review turn for the investigate combine step; a second review round; reanchoring or summarising old tool results; planning in Research mode

## Open questions

- Investigate combine step has no review turn; uncited claims there (e.g. `gen-inv-guide-beat-expe`) are the next likely teacher failures.
- False-premise answers state the filing's rounded growth ("15%") instead of a calculator result even after the review flags it (`gen-adv-false-premise-expe-2026q1`).
- Context management is truncation plus a hard cap; untested on long traces because the quick sets rarely hit it.
- Gold trajectories are narrow on some tasks (e.g. y/y routes); frozen, revisit only if full dev shows false failures.
- Category imbalance in dev: Investigate is mostly `reported_vs_model`; Multi-turn is mostly `mode_switch`.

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
| 2026-12-04 | Repo renamed `era-eval-and-distill`; `posttraining.md` → `distillation_plan.md` |
| 2026-12-04 | Framing: distillation (not "post-training" or "domain adaptation") in titles; SFT/DPO named as techniques |
| 2026-12-04 | No ablations for now; focus on data distribution analysis, domain-shift analysis and A/B tests between stages |
| 2026-12-04 | Six headline areas: retrieval, tool orchestration, final output, safety, efficiency, answer quality (judge, after calibration); format and refusal rates are diagnostics |
| 2026-12-04 | Debug set split into disjoint capability slices (core, safety, agentic), not nested easy/medium/hard tiers; difficulty is tracked inside each slice by baseline bucket |
| 2026-12-07 | Distillation go/no-go: **go**. Teacher Qwen3.6-27B (beats Qwen3.8-27B); 4B student clearly worth it, 9B marginal. Preliminary (pre-freeze debug set); superseded by the 4B vs teacher gap on the quick sets in [`results.md`](results.md#2-4b-student-vs-teacher-on-the-quick-sets) |
| 2026-12-07 | Freeze the Claude-verified bench, harness and rule scoring; iterate the INT4 teacher on a < 20 min quick set, full dev only overnight; judge later |
| 2026-12-07 | Fixes must not move the model's work into tools or harness: the no-model control must not pass a task a fix touches |
| 2026-12-07 | Teacher at temperature 0.2, k=1 for quick iteration; no thinking mode for teacher or student (too slow) |
| 2026-12-07 | Retrieval is validated (hit@8 80-90%+); no more retrieval testing unless asked |
| 2026-12-07 | Final answer is a typed `answer` tool call; strict tool schemas checked in code, patterns kept out of the model-facing schema; tool errors `{code, message, hint}`. MCP not used: it changes transport, not what the model sees |
| 2026-12-07 | Investigate re-plan removed (follow-ups in 5-10% of runs, no gain); `crosscheck` kept (only NYC TLC source, a frozen task needs it) |
| 2026-12-07 | Whole-number percent golds match answers that round to them; unit-handling tasks require the asked unit |
| 2026-12-07 | 4B gets its own prompt set and config (arm B) to measure tuning vs distillation; the distilled student trains and runs on the teacher's prompts |
| 2026-12-07 | Tuning the 4B (arm B) postponed until distillation is done |
| 2026-12-07 | Final teacher numbers: full dev k=4 on agent `2314fd7`; the test run was cancelled for now |
| 2026-12-07 | Agent repo reduced to `main` and local `dev` (= tuned teacher, ahead of `origin/dev`); stash dropped; `teacher`, `iterate/*` and worktrees removed. No agent README edits until all results are in |
| 2026-12-07 | Feasibility before scale: SFT, then DPO, are tested by training on the quick set and checking held-out quick2, before spending ~18 h on train-split rollouts. Feasibility adapters are throwaway (trained on dev) |
| 2026-12-07 | LoRA (r=16, attention, linear-attention and MLP projections) with Unsloth + TRL on one 16 GB card; full fine-tuning (~70 GB) does not fit. Base in bf16 |
| 2026-12-07 | SFT data = exact model calls from the agent's call log (system prompt, tools, messages, tool results, review turns), rendered with the student's chat template, thinking off; loss on assistant tokens only; only runs whose rule `pass` is true |
| 2026-12-07 | DPO pairs are step-level: same context, the student's bad action (tool error, repeat, malformed answer, failed final answer) vs the teacher's action at that state, accepted only if it parses, is not a repeat, runs without error in the real toolbox, and passes the answer validator and gold checks. DPO builds on the merged SFT model, which is also the reference; sigmoid + SFT loss |
| 2026-12-08 | Core sets: `core-train` 200, `core-dev` 50, `core-test` 100, `judge-cal` 30; plan in [`plan.md`](plan.md) |
| 2026-12-08 | Simplified: one `core` 300 from dev (teacher baseline, rollouts, 4B baseline), `core-test` 200 from test (4B only, plus one teacher run); rule-scored only, judge deferred. Consensus backtest is teacher-only, so no as-of cap on rollouts |
| 2026-12-08 | Judge: latest Gemma that fits GPU 2 (16 GB), calibrated against Claude labels with user spot-checks; multi-seed means eval seeds only |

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
| 2026-12-07 | Bench 1.1.0 rebuilt with per-turn modes; freeze guard (`eval/freeze.py`) and run stamps | `e0ed87b` |
| 2026-12-07 | No-model control agent; over-refusal counted only on failed abstention; temperature 0.2 | `85ebbdf`, `4d99043` |
| 2026-12-07 | Hard-weighted quick set (33) | `cfebf9b` |
| 2026-12-07 | Scorer: strict units for `unit_handling`; self-contained number/company parsing; whole-number percent rounding | `22b0e4e`, `6cd1151`, `d8250d5` |
| 2026-12-07 | Harness loads agent code from `agent_repo` (earlier `*-894ed42` runs had silently run the editable install) | `6cd1151` |
| 2026-12-07 | Quick set 2 (32, disjoint) and `iterset.py --exclude`; 4B serve preset | `3e92f31`, `db3e252` |
| 2026-12-07 | Agent `iterate/int4-teacher`: alias table, prompt rules (tickers, same-period values, follow-ups, two-decimal ratios, claims per number) | agent `928f234`, `92d9309` |
| 2026-12-07 | Agent `iterate/tool-fixes`: `financials` returns filed cumulative figures instead of deriving Q4, SQLite busy timeout, `thinking` from config; review turn for unverified claims and uncited numbers; rules for metric follow-ups, period ranges, partial answers; investigate re-plan removed | agent `241cd51`, `e0e8ed5`, `08e36d3` |
| 2026-12-07 | Agent `iterate/tool-interface`: typed answer tool, strict schemas, structured errors; period patterns hidden from the model | agent `69b672c`, `ff05b3d` |
| 2026-12-07 | Agent `iterate/prompt-sets`: `prompts/27b`, `prompts/4b`, `agent.prompt_set` | agent `2314fd7` |
| 2026-12-07 | Teacher quick set 0.697 → 0.970 (`894ed42` → `ff05b3d`), held-out quick2 0.969 | — |
| 2026-12-07 | Quick set 2 no-model control (9/32); model-dependent gap teacher 0.960 vs 4B 0.800 | `6f00a91` |
| 2026-12-07 | Training env and SFT pipeline (call-log builder, LoRA SFT); SFT feasibility: quick2 0.719 → 0.875 | `4445506`, `86043a3`, `7bdd0da` |
| 2026-12-07 | DPO pair builder (verified teacher fixes) and DPO script | `253ba54` |

## Ground rules

- Agent repo: work on local `dev`; it reaches `main` only by PR after the final teacher eval. Never merge unless asked. Eval work and docs live here.
- Never commit anything under `results/`.
- Fix gold in `eval/bench/testcases/imported/` or `drafted/`, then rebuild with `build.py ../equity-research-agent` and re-score.
- Don't look at test while iterating. Tune on `quick.tsv`, confirm on `quick2.tsv`.
- Commits: tagged one-line messages, no AI attribution; don't push or merge unless asked.

## Data notes

- TRIP 2025 operating income: 2026 10-Qs restate Q1/Q2 2025 (-15.0 -> -15.5M, 59.0 -> 57.9M) while the filed 9M (114M) and FY (80M) are the originals, so Q4 from FY - 9M (-34M) differs from FY minus the restated quarters (-32.4M). Source data, not a bug.
- Runs labelled `*-894ed42` before `eval-v1.7` ran the editable-install agent (`17b0fcc`), not the baseline; don't use them as a baseline.
