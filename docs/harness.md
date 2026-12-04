# Harness and scoring

```bash
uv sync
uv run python eval/bench/src/build.py ../equity-research-agent
eval/serve.sh qwen3.6-27b-fp8 8001
uv run python eval/harness/run.py --label <label> --split dev --k 4
uv run python eval/harness/run.py --label <label> --subset eval/bench/testcases/tasks/debug.tsv --k 4
uv run python eval/scoring/score.py results/<label>/dev
uv run python eval/scoring/taxonomy.py results/<label>/dev
uv run python eval/scoring/compare.py results/<a>/dev results/<b>/dev
uv run python eval/bench/src/debug.py results/baseline-27b/dev --size 200
```

Judge (after `score.py`, judge model on :8002):

```bash
uv run python eval/judge/judge.py results/<label>/dev
uv run python eval/judge/agreement.py results/<label>/dev
```

| Part | Behavior |
|---|---|
| Agent | Any agent behind `AgentUnderTest` (`eval/harness/agents/`); ERA is `agents/era.py`. The agent repo is run, never modified |
| Config | [`config.yaml`](../eval/harness/config.yaml) pins model, budgets, search, timeouts, retries; `run.py --set a.b=v` overrides a value |
| Runtime | Per-task deadline checked at every model and tool call; transient errors retried with backoff; SIGINT/SIGTERM stop cleanly; reruns resume |
| Errors | `agent_error` and `timeout` count against the agent; `harness_error` and `infra_error` are rerun on resume and never scored |
| Traces | One JSON trace per run: steps, tool calls, args, results, tokens, timing, agent commit, bench and config hashes |
| Injection | Tools are wrapped to plant the payload ([`inject.py`](../eval/harness/inject.py)) |
| Scoring | `score.py` writes `scores.jsonl` and `summary.json` (overall, by area, by mode, safety gate); `taxonomy.py` writes `taxonomy.json` |
| Compare | Paired Δ with bootstrap CI, McNemar exact test, fixed and broken task lists |
| Judge | Verdicts cached by model and prompt hash in `results/judge-cache.jsonl`; `agreement.py` reports κ and % agreement against `eval/judge/human.jsonl` |

**Locking the harness** (step 3): once harness changes settle, the agent commit, `config.yaml` hash and bench hash are frozen, and every run records them. A run with different hashes is not compared against the baseline.
