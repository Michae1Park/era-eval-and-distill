#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
OUT=results/cost-latency
AGENT=(agent_repo=../equity-research-agent-2314fd7 device=cuda)
SERVE=(--dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}'
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice --max-num-seqs 16 --gpu-memory-utilization 0.78)
HF=~/.cache/huggingface/hub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

step() { echo "[$(date '+%F %T')] $*"; }
snapshot() { "${PIN[@]}" training/.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$1', local_files_only=True))"; }
stop_port() {
  for pid in $(pgrep -f "vllm serve .*--port $1"); do kill "$pid" || true; done
  while pgrep -f "vllm serve .*--port $1" >/dev/null; do sleep 5; done
  sleep 10
}

bench() {
  local name=$1 path=$2
  local label=cost-$name-2314fd7
  test -s results/$label/test/scores.jsonl && { step "$name already done"; return; }
  step "$name: serve"
  CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve "$path" --served-model-name $name --port 8007 "${SERVE[@]}" > results/logs/serve-$name-8007.log 2>&1 &
  local deadline=$((SECONDS + 1200))
  until curl -sf localhost:8007/v1/models >/dev/null; do
    ((SECONDS > deadline)) && { step "$name: server did not come up"; exit 1; }
    sleep 10
  done
  nvidia-smi --query-gpu=timestamp,power.draw,memory.used --format=csv,noheader,nounits -lms 500 > $OUT/$name.gpu &
  local mon=$!
  local start=$SECONDS
  date +%s > $OUT/$name.start
  step "$name: eval"
  "${PIN[@]}" uv run python eval/harness/run.py --label $label --split test --subset $OUT/subset.tsv --k 2 --workers 8 \
    --set "${AGENT[@]}" generation.model=openai:$name generation.base_url=http://localhost:8007/v1
  echo $((SECONDS - start)) > $OUT/$name.wall
  date +%s > $OUT/$name.end
  kill $mon || true
  "${PIN[@]}" uv run python eval/scoring/score.py results/$label/test | tail -1
  stop_port 8007
}

bench 4b-base Qwen/Qwen3.5-4B
bench 4b-sft training/runs/core-sft/merged
bench 4b-refined training/runs/core-refine/merged
bench 4b-rpo-b training/runs/core-refine-rpo-eff-b/merged
bench teacher cyankiwi/Qwen3.6-27B-AWQ-INT4
bench teacher-refined training/runs/teacher-refine/awq
step "done"
