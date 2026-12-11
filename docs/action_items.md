# Action items

> **Answers:** Where are we now? Current state, next tasks, decisions and done log. Read this first when resuming.

Working log for picking up where we left off. Read this first when resuming. The high-level TODO list is [`plan.md`](plan.md); tick it when a step finishes. Methods are in [`evaluation.md`](evaluation.md) and [`distillation.md`](distillation.md), numbers in [`results.md`](results.md).

## Current state (2026-12-09): agent overhaul

**Priority:** the agent overhaul ([`plan.md`](plan.md#current-priority-agent-overhaul-from-2026-12-09), steps O0–O5). Distillation is paused until it's done.

| Item | State |
|---|---|
| Branches | `overhaul` in both repos. This repo branched from `distill` at `0ee243b`; the agent repo from `dev` at `a211d08`. Commit on `overhaul`; never merge without the user's go |
| Frozen baseline | Tags `baseline-v1` (this repo, `0ee243b`) and `eval-baseline-v1` (agent, `a211d08`). Local only; pushing is pending the user's go. Run outputs in `results/` are gitignored and exist only on this machine (a tarball was offered, not made) |
| Baseline numbers | [`results.md`](results.md) §5–8 and the README "Agent Eval" section: full-dev teacher pass@1 0.936 (pass^4 0.865) on agent `2314fd7`; overhaul agent `1520e32` 0.950 on 496 tasks, 0.952 vs. 0.936 on the 480 shared (§5.1, k=1); judged retrieval context sufficiency@8 0.898, Recall@8 0.960; forecast backtests 2025 and 2026 Q1–Q3 with EPS and revenue consensus; Q4 2026 forward forecasts (baseline only; actuals Feb 2027) |
| Servers | Teacher `cyankiwi/Qwen3.6-27B-AWQ-INT4` on port 8001, GPUs 0,1 (running). Judge Gemma 4 12B QAT on GPU 2, port 8002 (`eval/serve.sh gemma-4-12b-qat`). Restart the 4B with `eval/serve.sh qwen3.5-4b 8003` after stopping the judge |
| Q3 corpus for backtests | Agent `data/v4-q3` (gitignored), with the DB copy at `data/v4-q3/bt/parent_child.db`. Config overrides are in `eval/forecast/corpus/companies-q3.yaml` and `config-q3.yaml`. Run with `ERA_COMPANIES=<this repo>/eval/forecast/corpus/companies-q3.yaml CUDA_VISIBLE_DEVICES=2 uv run python eval/forecast/backtest.py ... --db <agent>/data/v4-q3/bt/parent_child.db`, then `eval/forecast/score.py --label <label>` |
| Retrieval eval | `eval/retrieval/run.py` (strict, stage ablation; run with `CUDA_VISIBLE_DEVICES=2`) and `eval/retrieval/judge.py` (teacher-judged relevance and sufficiency on the exact top 8). Outputs are in `results/retrieval/erabench-ask/` |
| Judgment eval | `eval/judgment/`: `tasks.yaml` (40 tasks, 12 `quick: true`) → `build.py` → `tasks.jsonl` + `quick.tsv`; `context.py` rebuilds the per-company reference and outcome files in `context/` from the Q3 corpus and `results/forecast/o0-defaults-2026q1q3`. Run: `ERA_COMPANIES=$PWD/eval/forecast/corpus/companies-q3.yaml uv run python eval/harness/run.py --label <label> --split judgment --modes research,investigate --subset eval/judgment/quick.tsv --k 1 --set db=data/v4-q3/bt/parent_child.db`. Judge: `uv run python eval/judgment/judge.py <label>` (Gemma 4 12B QAT, `eval/serve.sh gemma-4-12b-qat` on GPU 2, port 8002); paired: `judge.py --compare <base> <new>` |
| Reporting | `python eval/core_report.py <subset.tsv> <scored run dirs...> [--by mode\|category]`. All of dev is `eval/subsets/dev-all.tsv`. The full-dev teacher run dirs are `full-dev-teacher-2314fd7`, `dev-teacher-fill-2314fd7`, `dev-teacher-fill2-2314fd7`, `core-teacher-topup-2314fd7` and `dev-teacher-topup3-3528edc`, each with `/dev` |

## Agent overhaul

### Why: the agent routes, it doesn't reason

The user's test: if a spreadsheet, or a web app with a "calculate guidance" button, could do what the agent does, the agent isn't doing its job. Evidence from the baseline:

| Finding | Evidence |
|---|---|
| Research is lookups | Templated questions answered by one tool: median 1 call; 307 of 528 runs made exactly one call; 0 required points; pass@1 0.992. Only valuation needs 11–19 calls |
| The LLM forecast layer is a coin flip | The improved proposer (agent `a211d08`: 3 votes, events input, below-the-line drivers) cut median EPS error 24.3% → 18.4% (2026) and 58.8% → 45.1% (2025), but was closer than the defaults on only 9/17 and 12/24 changed forecasts (p = 1.0). Consensus is still better on the 2025 holdout (EPS 22.2% vs. 34.4%; revenue 1.9% vs. 2.6%, p = 0.001) |
| Its reasoning errors | ABNB: revenue guidance read as nights growth (code already applied that guidance); TRIP: management tone taken as evidence; UBER: a value that contradicted its own rationale ([`results.md`](results.md) §8.3) |
| Investigate is unreliable | pass@4 0.930 but pass^4 0.408; tool-use area 0.694 |

**What causes it in the agent:**

| # | Cause | Where |
|---|---|---|
| 1 | Tools return finished conclusions, so the LLM just routes and repeats them | `agent/tools.py`: `model_view`, `variance_review`, `compare_peers` |
| 2 | The model is read-only: no assumption changes, drafts or diffs; changes live in a one-shot pipeline step (S4) | `research/pipeline.py`, `research/propose.py` |
| 3 | The answer schema only holds numeric claims; the review loop flags judgments as unverified | `agent/loop.py` (`REVIEW`), answer schema, prompts |
| 4 | No reasoning budget: `thinking=False` in the proposer; Investigate plans once | `research/propose.py`, `agent/plan.py` |
| 5 | Missing or wrong inputs: no consensus tool; events only as a pipeline step; history not adjusted for splits (BKNG 25-for-1 on 2026-04-02) or discontinued operations (TRIP TheFork, Q2 2026) | data layer, `research/model/history.py` |

### Design

**Principle:** code computes every number. The LLM decides what to believe and what to change, backed by cited evidence. The deterministic baseline is always computed alongside so the LLM's value-add is measured. This moves work out of tools and into the LLM; it never moves LLM work into tools.

**Tools:** primitives and actions instead of conclusions.

| Tool | What it does | Enables |
|---|---|---|
| `model_assumptions` | Every driver: value, source (default, anchor or proposal), formula, history | Questioning assumptions |
| `explain_line` | Decomposes a forecast line into drivers | Finding what drives a number |
| `events` | The events review on demand | Reconciling with what changed |
| `set_assumption` | A bounded value, evidence required, written to a draft version | Acting on a view |
| `compare_versions` | Draft vs. base: changed lines, EPS and price-target effect | Showing impact |
| `note` | Hypotheses and findings with evidence, kept through the run | Working memory |
| `variance_review`, `compare_peers` | Return decompositions and data, not narratives | The LLM explains |

**Harness:**
- A research workflow in the prompt: orient → interrogate → conclude → act → challenge → answer.
- Thinking and a larger budget for Research and Investigate; Ask stays strict and cheap.
- Investigate replans after each sub-result.
- Review keeps exact checks on numbers but accepts typed judgments that cite evidence.

**Answer schema additions:** `view`, `assumptions_at_risk` (driver, why, evidence, scenario impact), `disagreements` (model vs. guidance vs. consensus, which one to believe and why), `proposed_changes` (from → to, evidence, draft version), `would_change_my_mind`, `confidence`.

**Eval (this repo, built first):**
- Judgment tasks with rubrics, judged by a calibrated LLM judge.
- Outcome backtests: do the changes beat the defaults, do flagged risks materialize, are direction calls right vs. consensus.
- Process metrics from traces.
- Regression against `baseline-v1`.

**Trade-offs:**
- More tokens and latency in Research and Investigate.
- A harder distillation target for the 4B.
- Rubric scores depend on judge calibration.

## Next up (overhaul)

- [x] **O0 data basis** done (agent `215aad1`): gate holds; details in [`plan.md`](plan.md#o0-data-basis-agent-repo). Unit tests: 18 failures exist before and after the change (same set), not caused by it. Was: find where per-share history and revenue history are built (`research/model/history.py`, `research/datapack.py`, the facts layer). Add split adjustment from the split events in the filings (or XBRL `StockholdersEquityNoteStockSplitConversionRatio`) and continuing-operations restatement when filings reclassify. Rerun `defaults-2025` and `defaults-2026q1q3`; check BKNG 2026Q1 and TRIP 2026Q2–Q3
- [ ] **O1 judgment eval:** tasks, judge, outcome and process scoring built (`aa51bcf`); quick-set baseline on agent `215aad1` (eval-baseline-v1 + O0 data fix) running. Left: full 40 × k=4 baseline, judge calibration (user labels a sample), regression set. Was: design the task schema (rubric points, gold evidence, as-of), draft ~40 tasks, outcome scorer, process metrics, judge calibration with user labels. Then run the current agent (`eval-baseline-v1`) k=4 as the baseline. The bench is frozen at `eval-v1.9`: add judgment tasks as a new versioned set with its own tag, without changing frozen tasks
- [ ] Then O2 → O3 → O4 → O5 in order, each behind its gate ([`plan.md`](plan.md#current-priority-agent-overhaul-from-2026-12-09))

- [ ] **O4 full24 sweep (`full24-eb4a438`, holdout `holdout-2025q4-eb4a438`):** final analysis against the pass criteria when it ends; §8.5 of `results.md` filled in from `eval/forecast/public.py` output only
- [ ] **O4 post-mortem targets** (agent-only large misses, 2026-12-10, mean ensemble): LYFT Q1 revenue (one-off reserve left in the take-rate base), TRIP Q1 revenue (decline under-modelled), DASH Q2 EPS (unanimous cost cut on a good default). Also TRIP Q2 EPS (Q1 net interest carried as recurring). Common failure: a pattern applied as if recurring; unanimous votes are not evidence. Reconciler fix: close the unanimous-weak loophole for cost/margin and below-the-line drivers
- [ ] **GAAP full24 known issue (found 2026-12-10):** the answer review could drop `proposed_changes` from a revised answer (fixed in agent `7a98575`); in `full24-eb4a438` it hit 1 of 72 runs (CART Q3 vote 0 lost 2 changes), so CART Q3's mean ensemble is off by that vote. Rerun with the GAAP post-mortem fix
- [ ] **O4b non-GAAP EPS** ([`nongaap.md`](nongaap.md)): next after the sweep wrap-up; before the GAAP post-mortem fix
- [ ] **Non-GAAP bridge follow-ups (2026-12-11):** (1) use the company's non-GAAP diluted share count where reported; in a GAAP loss quarter the GAAP count excludes antidilutive shares (check TRIP Q1). (2) keep a per-company definition note (SBC, acquired amortization, other exclusions) read from each release's reconciliation, so a definition change that breaks `ng_other` is visible
- [x] **Full-dev k=1** (`full-dev-1520e32`): done 2026-12-11 09:00, pass@1 0.950 (§5.1, README updated). Left: tag `baseline-v2` (user's call); the judge for 219 runs; the as-of trap fail and the Investigate slowdown

## Carried over from the baseline work

- [x] **Retrieval audit:** labeled by Claude (2026-12-10): relevance 39/40, sufficiency 37/40; in `results.md` §7.2
- [ ] **README walkthrough with the user:** task success is done (`c67462e`). Retrieval and forecasts sections are next for review
- [ ] **Q4 2026 proposer forecasts:** don't rerun until the backtest's consensus comparison is settled (user, 2026-12-09); it now needs O4 anyway
- [ ] **BKNG and TRIP basis breaks:** footnoted in the README and results §8; fixed properly in O0
- [ ] **Push tags** `baseline-v1` and `eval-baseline-v1`: waiting on the user's go
- [ ] **`core-test` runs** (control, 4B, teacher) for distillation: still to do once distillation resumes
- [ ] **Retrieval real misses** (~16 of 236): guidance-vs-actual questions missing the prior quarter's guidance range; two-company questions missing one company. Fix in the agent (search planning) during O2/O3

## State at 2026-12-07 (distillation track, paused)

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

## Next up (distillation, paused)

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

- [ ] **Future work: forecast post-mortem fixes** (deferred 2026-12-11; not part of the current overhaul). Fixes: the GAAP ensemble must not override guidance-solved drivers (UBER Q2 adj. EBITDA 17% over guidance); close the unanimous cost-cut loophole (DASH Q2, CART Q1/Q3 EPS); rerun CART Q3 (lost vote); non-GAAP share count and per-company definition notes (below). Rerun: GAAP full24 overnight, regenerate the non-GAAP base, full 11, then re-score consensus and rebuild the README tables. Full-dev only if shared prompts or tools change (else a research + investigate regression). Expected: revenue pass 15 → 16 of 24, EPS vs. consensus pass 10 → 11–12 of 16, GAAP EPS in the ballpark 5 → up to 8 of 23. Shared misses (LYFT Q1, TRIP Q1/Q3, UBER Q1 revenue; below-the-line EPS swings) are untouched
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
| 2026-12-04 | Repo renamed `era-eval-and-distill`; `posttraining.md` → `distillation.md` |
| 2026-12-04 | Framing: distillation (not "post-training" or "domain adaptation") in titles; SFT/DPO named as techniques |
| 2026-12-04 | No ablations for now; focus on data distribution analysis, domain-shift analysis and A/B tests between stages |
| 2026-12-04 | Six headline areas: retrieval, tool orchestration, final output, safety, efficiency, answer quality (judge, after calibration); format and refusal rates are diagnostics |
| 2026-12-04 | Debug set split into disjoint capability slices (core, safety, agentic), not nested easy/medium/hard tiers; difficulty is tracked inside each slice by baseline bucket |
| 2026-12-07 | Distillation go/no-go: **go**. Teacher Qwen3.6-27B (beats Qwen3.8-27B); 4B student clearly worth it, 9B marginal. Preliminary (pre-freeze debug set); superseded by the 4B vs teacher gap on the quick sets in [`results.md`](results.md#2-4b-student-vs-teacher-on-the-quick-sets) |
| 2026-12-11 | Forecast post-mortem fixes (anchor override, cost-cut loophole, non-GAAP share count) are future work, listed under Later; published forecast results stay on `eb4a438` (GAAP) and `1520e32` (non-GAAP) |
| 2026-12-11 | The overhaul as built is valid: research reviews the model in one bundled call and reasons in thinking. The O2 primitive tools (`model_assumptions`, `explain_line`, `set_assumption`, `compare_versions`, `note`) become future work on branch `tool-revamp`, started after the current changes are wrapped up |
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
| 2026-12-08 | Full dev is the headline baseline (unbiased); `core` (300 from dev, by teacher–4B gap) is for training and comparisons, `core-test` (200 from test) only for 4B before vs. after; quick sets are validation |
| 2026-12-08 | Retrieval is reported on the final top 8 the agent receives, judged: context sufficiency@8 headline, answer-bearing Hit/Recall/nDCG@8; strict gold-quote scoring is the lower bound; stage metrics are engineering diagnostics only |
| 2026-12-09 | The forecast LLM proposer stays an ablation; production forecasts are the no-LLM defaults until the LLM beats them per forecast on the holdout |
| 2026-12-09 | Consensus compared for EPS (same-basis quarters only) and revenue (all quarters); KPI consensus has no free source |
| 2026-12-09 | Minimise eval runs (user): roll out the O2/O3 features first, then one judgment quick-set eval (12 tasks, k=1, ~30 min) and a post-mortem; no eval after each change. The full 40 × k=4 and the regression sets only at gates. The judgment baseline is agent `215aad1` (eval-baseline-v1 plus the O0 data fix), so later gains measure reasoning, not data basis |
| 2026-12-09 | Consensus is eval-only (user): it scores forecasts (defaults vs. agent vs. consensus vs. actuals) and is never an agent tool or input |
| 2026-12-09 | Thinking mode on for Research and Investigate (user). Research is built and tested first; Investigate and multi-turn are not tested until Research is down. Tools are designed to keep tool calls few |
| 2026-12-09 | Gate before anything new (user): (1) the judgment quick set, then (2) the 2026 Q1–Q3 backtest (8 companies × 3 quarters = 24 forecasts) with the new Research agent as the forecaster, applying its proposed changes. Iterate on UBER and EXPE only (6 forecasts; EXPE replaced BKNG on 2026-12-09, since on UBER+BKNG even the pre-overhaul agent was 0/4 vs. consensus on EPS); all 8 companies once they show improvement. Pass: its EPS and revenue forecasts differ from the deterministic defaults, are closer to the actuals than the defaults, and ideally beat consensus. Traces must show the agent reasoning across several calls (no single call doing the work); Research's median tool calls must be above 1 (it was 1 before the overhaul). O4, the Ask regression run and the 4B prompts wait for this |
| 2026-12-09 | Bugs before agent (user): every overhaul run is triaged into infrastructure, harness, tool/code and agent failures; the first three are fixed before the agent is iterated on. Research must still answer the frozen bench's Research questions (pass@1 0.992 before the overhaul) |
| 2026-12-09 | Judgment judge is Gemma 4 12B QAT (`google/gemma-4-12B-it-qat-w4a16-ct`, 9.6 GiB), the largest Gemma 4 that fits GPU 2 with a 16k context (26B-A4B AWQ is 16 GiB). It replaces gpt-oss-20b, which was a stopgap. Uncalibrated until the user labels a sample |
| 2026-12-09 | The four street tasks became guidance tasks (should we sit above, at or below the guidance midpoint?), scored as direction calls; consensus stays eval-only |
| 2026-12-09 | Baseline frozen as tags `baseline-v1` / `eval-baseline-v1`. **Agent overhaul** on branch `overhaul` in both repos; distillation paused. This revisits 2026-12-03 (the agent repo is no longer frozen: it changes on `overhaul`, and the baseline is the tag), 2026-12-07 no thinking mode (thinking to be tested for Research and Investigate), and 2026-12-07 re-plan removal (to be re-measured on judgment tasks, not the quick sets) |
| 2026-12-10 | Forecast success (user): closeness to the published actuals first, parity with consensus second; beating the defaults is secondary and keeping good defaults is valid |
| 2026-12-10 | A reconciler judges proposed changes on cited evidence (strong / moderate / weak); kept values must be ones some vote proposed. Mean ensemble kept beside it |
| 2026-12-10 | Missing earnings-call transcripts are a documented limitation, not added to the corpus |
| 2026-12-10 | Consensus (Alpha Vantage, personal non-commercial licence) is published only as aggregates (medians over ≥ 5 forecasts) and graded marks (big win / win / tie / loss / big loss, by ballpark bands); raw values stay in gitignored files. History rewritten and force-pushed to remove earlier raw values |
| 2026-12-10 | Framing (proposed, pending the final same-basis EPS count): "on par with street consensus despite its later information; most large misses are shared with consensus". EPS vs. consensus is judged only on same-basis quarters (street EPS is mostly adjusted) |
| 2026-12-10 | Retrieval judge audit and judgment-judge calibration done by Claude as labeler (user); judgment judge κ 0.70 overall, lenient on alternative/change/call |
| 2026-12-10 | Non-GAAP EPS (user): a forecast toggle on a separate path (overlay template, own prompts, own outputs); only companies that report non-GAAP EPS (BKNG, EXPE, TRIP, UBER Q2–Q3); built on the frozen reconciled GAAP base from `full24-eb4a438`; 3 votes + bridge reconciler, 12 calls per vote; tune 4 → validate 4 → full 11. Design in [`nongaap.md`](nongaap.md) |
| 2026-12-10 | Reconciler dropped (user): on full24 it lost to the mean ensemble on EPS (9 closer vs. 13 worse; median error 24.6% vs. 17.9%) and added the UBER Q2 revenue miss through wrong "strong" ratings. Code stays as an ablation; the mean ensemble is the combiner from here on, for GAAP and non-GAAP |
| 2026-12-10 | Non-GAAP misses are read like GAAP ones (user): a large miss is acceptable if it is on par with or better than the same-basis consensus miss for that quarter |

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
