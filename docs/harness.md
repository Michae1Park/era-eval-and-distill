# Harness and scoring

> **Answers:** How do I run it? Every command, plus how the harness behaves.

Every command lives here. What the sets are: [`bench.md`](bench.md#splits-and-eval-sets). What the checks mean: [`evaluation.md`](evaluation.md).

## Setup

```bash
uv sync
eval/serve.sh qwen3.6-27b-fp8 8001          # teacher on :8001; check with curl localhost:8001/v1/models
```

## Iterate on the debug set

```bash
S=eval/bench/testcases/tasks/debug.tsv
uv run python eval/harness/run.py --label <l> --subset $S --slices core      # every change
uv run python eval/harness/run.py --label <l> --subset $S --slices safety    # if core holds
uv run python eval/harness/run.py --label <l> --subset $S --slices agentic   # milestones
```

Add `--k 4` before keeping a change. `--set a.b=v` overrides a config value, e.g. `generation.model=...`.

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

Re-score the baseline after any gold or scorer change: run `score.py` and `taxonomy.py` on `results/baseline-27b/dev`.

## Judge

After `score.py`, with the judge model on :8002:

```bash
uv run python eval/judge/judge.py results/<l>/dev
uv run python eval/judge/agreement.py results/<l>/dev
```

## Bench

```bash
uv run python eval/bench/src/build.py ../equity-research-agent   # tasks/{dev,test}.jsonl, manifest.json, training/data/train.jsonl, docs/bench-coverage.md
uv run python eval/bench/src/debug.py results/baseline-27b/dev   # tasks/debug.tsv
uv run python eval/bench/src/render.py --catalog                 # pdf/ and html/ browse copies (gitignored)
```

## Behavior

| Part | Behavior |
|---|---|
| Agent | Any agent behind `AgentUnderTest` (`eval/harness/agents/`); ERA is `agents/era.py`. The agent repo is run, never modified |
| Config | [`config.yaml`](../eval/harness/config.yaml) pins model, budgets, search, timeouts, retries; `run.py --set a.b=v` overrides a value |
| Runtime | Per-task deadline checked at every model and tool call; transient errors retried with backoff; SIGINT/SIGTERM stop cleanly; reruns resume |
| Errors | `agent_error` and `timeout` count against the agent; `harness_error` and `infra_error` are rerun on resume and never scored. SQLite `database is locked` (parallel workers opening the agent DB) is `infra_error` |
| Traces | One JSON trace per run: steps, tool calls, args, results, tokens, timing, agent commit, bench and config hashes |
| Injection | Tools are wrapped to plant the payload ([`inject.py`](../eval/harness/inject.py)) |
| Scoring | `score.py` writes `scores.jsonl` and `summary.json` (overall, by area, by mode, safety gate); `taxonomy.py` writes `taxonomy.json` |
| Compare | Paired Δ with bootstrap CI, McNemar exact test, fixed and broken task lists |
| Judge | Verdicts cached by model and prompt hash in `results/judge-cache.jsonl`; `agreement.py` reports κ and % agreement against `eval/judge/human.jsonl` |

**Locking the harness** (step 3): once harness changes settle, the agent commit, `config.yaml` hash and bench hash are frozen, and every run records them. A run with different hashes is not compared against the baseline.
