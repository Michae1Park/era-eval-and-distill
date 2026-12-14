#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
TASKS=eval/bench/testcases/tasks
LABEL=core-test-4b-base-prompt4b-2314fd7
AGENT_REPO=../equity-research-agent-2314fd7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

step() { echo "[$(date '+%F %T')] $*"; }

step "serve the 4B base"
CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve Qwen/Qwen3.5-4B --served-model-name base-4b --port 8005 \
  --dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice --max-num-seqs 16 --gpu-memory-utilization 0.40 \
  > results/logs/serve-base-4b-prompt4b-8005.log 2>&1 &
deadline=$((SECONDS + 1200))
until curl -sf localhost:8005/v1/models >/dev/null; do
  ((SECONDS > deadline)) && { step "server did not come up"; exit 1; }
  sleep 10
done

step "core-test, base 4B with the 4b prompt set (k=4, 16 workers)"
"${PIN[@]}" uv run python eval/harness/run.py --label $LABEL --split test --subset $TASKS/core-test.tsv --k 4 --workers 16 \
  --set agent_repo=$AGENT_REPO device=cuda agent.prompt_set=4b generation.model=openai:base-4b generation.base_url=http://localhost:8005/v1
"${PIN[@]}" uv run python eval/scoring/score.py results/$LABEL/test | tail -1
"${PIN[@]}" uv run python eval/core_report.py $TASKS/core-test.tsv results/$LABEL/test || step "core_report failed (non-fatal)"
"${PIN[@]}" training/.venv/bin/python training/stats.py results/core-test-4b-base-2314fd7/test results/$LABEL/test || true
for pid in $(pgrep -f "vllm serve .*--port 8005"); do kill "$pid" || true; done
step "done"
