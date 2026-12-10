#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
MODEL=cyankiwi/Qwen3.6-27B-AWQ-INT4
EVAL=core-test-teacher-2314fd7

step() { echo "[$(date '+%F %T')] $*"; }
wait_port() { until curl -sf "localhost:$1/v1/models" >/dev/null; do sleep 10; done; }

step "wait for teacher download"
while pgrep -f "hf download $MODEL" >/dev/null; do sleep 30; done

step "serve teacher"
CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve $MODEL --port 8001 --gpu-memory-utilization 0.92 --max-num-seqs 16 \
  --dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice > results/logs/serve-teacher-awq-8001.log 2>&1 &
wait_port 8001

step "eval on core-test"
"${PIN[@]}" uv run python eval/harness/run.py --label $EVAL --split test --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 16 \
  --set agent_repo=../equity-research-agent-2314fd7 generation.model=openai:$MODEL generation.base_url=http://localhost:8001/v1
"${PIN[@]}" uv run python eval/scoring/score.py results/$EVAL/test | tail -1
"${PIN[@]}" uv run python eval/core_report.py eval/bench/testcases/tasks/core-test.tsv results/$EVAL/test
"${PIN[@]}" training/.venv/bin/python training/stats.py results/core-test-4b-sft-core-2314fd7/test results/$EVAL/test
step "done"
