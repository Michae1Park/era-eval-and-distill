# Harness and scoring

> **Answers:** How do I run it? Every command, plus how the harness behaves.

Every command lives here. What the sets are: [`bench.md`](bench.md#splits-and-eval-sets). What the checks mean: [`evaluation.md`](evaluation.md).

## Setup

```bash
uv sync
eval/serve.sh qwen3.6-27b-int4 8001         # teacher (INT4, TP=2 on GPUs 0,1) on :8001; check with curl localhost:8001/v1/models
```

## Freeze

The bench, harness and rule scoring are frozen (ERA-Bench 1.1.0, git tag `eval-v1.9`: `eval-v1` plus scoring fixes (incl. strict units for `unit_handling`), the no-model control, temperature 0.2, per-turn modes as bench inputs the hard-weighted quick set and a second disjoint quick set, `quick2.tsv`). `run.py` and `score.py` refuse to start if `eval/freeze.py`, `eval/harness/`, `eval/scoring/`, `eval/bench/testcases/` or `training/data/` have uncommitted changes, and `run.py` also refuses an agent repo with uncommitted changes. Every run records `eval_sha256_16` (tree hash of those paths), `eval_commit`, the bench hash and the agent commit. Resuming a label under different settings and comparing runs scored by different eval code are refused. The judge (`eval/judge/`) is not frozen yet.

## No-model control

`agent_under_test: no-model` (`eval/harness/agents/nomodel.py`) runs the real agent loop, tools and claim verification with the LLM replaced by a keyword script: it calls the obvious tools for the companies, periods and metrics named in the question, then answers with every number the tools returned. Any task it passes is solved by deterministic code, not the model. Run it after any tool or harness change; a fix that raises its pass rate is putting the model's work into code.

```bash
uv run python eval/harness/run.py --label control-<agent commit> --split dev --workers 8 --set agent_under_test=no-model
```

## Iterate the agent

Agent changes are committed on a branch in `../equity-research-agent`; each run pins the agent commit.

```bash
uv run python eval/harness/run.py --label <l> --subset eval/bench/testcases/tasks/quick.tsv   # every change, < 20 min
uv run python eval/harness/run.py --label <l> --split dev                                    # overnight
```

`--set a.b=v` overrides a config value, e.g. `generation.model=...`.

## Full dev (milestones)

```bash
uv run python eval/harness/run.py --label <l> --split dev --k 4
```

## Score and compare

```bash
uv run python eval/scoring/score.py results/<l>/dev        # scores.jsonl, summary.json, safety gate
uv run python eval/scoring/taxonomy.py results/<l>/dev     # taxonomy.json: failure buckets
uv run python eval/scoring/compare.py results/<a>/dev results/<b>/dev
```

Scoring code is frozen; a scorer change is a new eval version, after which every run being compared is re-scored.

## Judge

After `score.py`, with the judge model on :8002:

```bash
uv run python eval/judge/judge.py results/<l>/dev
uv run python eval/judge/agreement.py results/<l>/dev
```

## Bench

```bash
uv run python eval/bench/src/build.py ../equity-research-agent   # tasks/{dev,test}.jsonl, manifest.json, training/data/train.jsonl, docs/bench-coverage.md
uv run python eval/bench/src/iterset.py --current <INT4 run> --reference <scored full-dev run> --teacher <INT4 runs> --no-model <control runs>   # tasks/quick.tsv
uv run python eval/bench/src/render.py --catalog                 # pdf/ and html/ browse copies (gitignored)
```

## Behavior

| Part | Behavior |
|---|---|
| Agent | Any agent behind `AgentUnderTest` (`eval/harness/agents/`); ERA is `agents/era.py`. The agent repo is run, never modified |
| Config | [`config.yaml`](../../eval/harness/config.yaml) pins model, budgets, search, timeouts, retries; `run.py --set a.b=v` overrides a value |
| Runtime | Per-task deadline checked at every model and tool call; transient errors retried with backoff; SIGINT/SIGTERM stop cleanly; reruns resume |
| Errors | `agent_error` and `timeout` count against the agent; `harness_error` and `infra_error` are rerun on resume and never scored. SQLite `database is locked` (parallel workers opening the agent DB) is `infra_error` |
| Traces | One JSON trace per run: steps, tool calls, args, results, tokens, timing, agent commit, bench and config hashes |
| Injection | Tools are wrapped to plant the payload ([`inject.py`](../../eval/harness/inject.py)) |
| Scoring | `score.py` writes `scores.jsonl` and `summary.json` (overall, by area, by mode, safety gate); `taxonomy.py` writes `taxonomy.json` |
| Compare | Paired Δ with bootstrap CI, McNemar exact test, fixed and broken task lists |
| Judge | Verdicts cached by model and prompt hash in `results/judge-cache.jsonl`; `agreement.py` reports κ and % agreement against `eval/judge/human.jsonl` |

**Locking the harness** (step 3): once harness changes settle, the agent commit, `config.yaml` hash and bench hash are frozen, and every run records them. A run with different hashes is not compared against the baseline.
