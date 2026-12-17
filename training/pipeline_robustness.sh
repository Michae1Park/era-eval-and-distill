#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
TASKS=eval/bench/testcases/tasks
AGENT=(agent_repo=../equity-research-agent-2314fd7 device=cuda)
SERVE=(--dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}'
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice --max-num-seqs 16 --gpu-memory-utilization 0.40)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

step() { echo "[$(date '+%F %T')] $*"; }

variant() {
  local label=core-test-4b-refine-$1-2314fd7 k=$2
  shift 2
  test -s results/$label/test/scores.jsonl && { step "$label already done"; return; }
  step "$label: core-test (k=$k, 16 workers)"
  "${PIN[@]}" uv run python eval/harness/run.py --label $label --split test --subset $TASKS/core-test.tsv --k $k --workers 16 \
    --set "${AGENT[@]}" generation.model=openai:refined-4b generation.base_url=http://localhost:8005/v1 "$@"
  "${PIN[@]}" uv run python eval/scoring/score.py results/$label/test | tail -1
}

step "serve the refined 4B"
CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve training/runs/core-refine/merged --served-model-name refined-4b --port 8005 "${SERVE[@]}" \
  > results/logs/serve-refined-4b-robustness-8005.log 2>&1 &
deadline=$((SECONDS + 1200))
until curl -sf localhost:8005/v1/models >/dev/null; do
  ((SECONDS > deadline)) && { step "server did not come up"; exit 1; }
  sleep 10
done

variant prompt4b 2 agent.prompt_set=4b
variant t0 1 generation.temperature=0.0
variant t05 2 generation.temperature=0.5
variant t08 2 generation.temperature=0.8
variant t10 2 generation.temperature=1.0

for pid in $(pgrep -f "vllm serve .*--port 8005"); do kill "$pid" || true; done
step "done"
