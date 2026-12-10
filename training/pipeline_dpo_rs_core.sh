#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
EVAL=core-test-4b-sft-dpo-rs-core-2314fd7
SERVE=(--dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}'
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice)

step() { echo "[$(date '+%F %T')] $*"; }
stop_port() { pkill -f "vllm serve .*--port $1" || true; while pgrep -f "vllm serve .*--port $1" >/dev/null; do sleep 5; done; sleep 10; }
wait_port() { until curl -sf "localhost:$1/v1/models" >/dev/null; do sleep 10; done; }

step "train DPO (rejection sampling)"
(cd training && "${PIN[@]}" .venv/bin/python dpo.py data/dpo-rs-core-k8-filtered.jsonl --base runs/core-sft/merged --out runs/core-sft-dpo-rs --epochs 1)

step "wait for teacher-fix DPO pipeline"
while pgrep -f "pipeline_dpo_core.sh" >/dev/null; do sleep 60; done
grep -q "\] done$" results/logs/pipeline-dpo-core.log
stop_port 8005

step "serve DPO-RS model"
CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve training/runs/core-sft-dpo-rs/merged --served-model-name core-sft-dpo-rs --port 8006 \
  --gpu-memory-utilization 0.40 --max-num-seqs 16 "${SERVE[@]}" > results/logs/serve-dpo-rs-8006.log 2>&1 &
wait_port 8006

step "eval on core-test"
"${PIN[@]}" uv run python eval/harness/run.py --label $EVAL --split test --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 16 \
  --set agent_repo=../equity-research-agent-2314fd7 generation.model=openai:core-sft-dpo-rs generation.base_url=http://localhost:8006/v1
"${PIN[@]}" uv run python eval/scoring/score.py results/$EVAL/test | tail -1
"${PIN[@]}" uv run python eval/core_report.py eval/bench/testcases/tasks/core-test.tsv results/$EVAL/test
"${PIN[@]}" training/.venv/bin/python training/stats.py results/core-test-4b-sft-core-2314fd7/test results/$EVAL/test
"${PIN[@]}" training/.venv/bin/python training/stats.py results/core-test-4b-sft-dpo-core-2314fd7/test results/$EVAL/test
stop_port 8006
step "done"
