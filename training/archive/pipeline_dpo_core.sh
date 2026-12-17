#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
SAMPLE=results/core-4b-sft-k8-2314fd7
EVAL=core-test-4b-sft-dpo-core-2314fd7
SERVE=(--dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}'
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice)

step() { echo "[$(date '+%F %T')] $*"; }
stop_port() { pkill -f "vllm serve .*--port $1" || true; while pgrep -f "vllm serve .*--port $1" >/dev/null; do sleep 5; done; sleep 10; }
wait_port() { until curl -sf "localhost:$1/v1/models" >/dev/null; do sleep 10; done; }

if [ ! -s training/data/dpo-core-k8.jsonl ]; then
  step "wait for sampling"
  while pgrep -f "run.py --label core-4b-sft-k8-2314fd7" >/dev/null; do sleep 60; done
  grep -q '"status": "finished"' results/logs/core-4b-sft-k8-2314fd7.log

  test -s $SAMPLE/telemetry.db
  step "score sampling"
  "${PIN[@]}" uv run python eval/scoring/score.py $SAMPLE/dev | tail -1

  step "serve teacher"
  stop_port 8004
  CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve Qwen/Qwen3.6-27B-FP8 --port 8001 --gpu-memory-utilization 0.92 --max-num-seqs 12 "${SERVE[@]}" \
    > results/logs/serve-teacher-8001.log 2>&1 &
  wait_port 8001

  step "build DPO pairs"
  (cd training && CUDA_VISIBLE_DEVICES= "${PIN[@]}" .venv/bin/python build_dpo.py ../$SAMPLE/dev --out data/dpo-core-k8.jsonl --teacher-model Qwen/Qwen3.6-27B-FP8)
  stop_port 8001
fi
(cd training && python3 filter_dpo.py data/dpo-core-k8.jsonl --out data/dpo-core-k8-filtered.jsonl)

step "train DPO"
test -s training/runs/core-sft-dpo/merged/config.json || (cd training && "${PIN[@]}" .venv/bin/python dpo.py data/dpo-core-k8-filtered.jsonl --base runs/core-sft/merged --out runs/core-sft-dpo --epochs 1)

step "serve DPO model"
CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve training/runs/core-sft-dpo/merged --served-model-name core-sft-dpo --port 8005 \
  --gpu-memory-utilization 0.40 --max-num-seqs 16 "${SERVE[@]}" > results/logs/serve-dpo-8005.log 2>&1 &
wait_port 8005

step "eval on core-test"
"${PIN[@]}" uv run python eval/harness/run.py --label $EVAL --split test --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 16 \
  --set agent_repo=../equity-research-agent-2314fd7 generation.model=openai:core-sft-dpo generation.base_url=http://localhost:8005/v1
"${PIN[@]}" uv run python eval/scoring/score.py results/$EVAL/test | tail -1
"${PIN[@]}" uv run python eval/core_report.py eval/bench/testcases/tasks/core-test.tsv results/$EVAL/test
"${PIN[@]}" training/.venv/bin/python training/stats.py results/core-test-4b-sft-core-2314fd7/test results/$EVAL/test
step "done"
