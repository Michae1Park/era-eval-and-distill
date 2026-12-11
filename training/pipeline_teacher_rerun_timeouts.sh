#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
MODEL=cyankiwi/Qwen3.6-27B-AWQ-INT4
EVAL=core-test-teacher-2314fd7
TRACES=results/$EVAL/test/traces.jsonl

step() { echo "[$(date '+%F %T')] $*"; }
wait_port() {
  local deadline=$((SECONDS + 1800))
  until curl -sf "localhost:$1/v1/models" >/dev/null; do
    if ((SECONDS > deadline)) || ! pgrep -f "vllm serve .*--port $1" >/dev/null; then
      step "server on port $1 did not come up"; exit 1
    fi
    sleep 10
  done
}
stop_port() {
  for pid in $(pgrep -f "vllm serve .*--port $1"); do kill "$pid" || true; done
  while pgrep -f "vllm serve .*--port $1" >/dev/null; do sleep 5; done
  sleep 10
}

step "wait for the teacher eval and the refinement / RPO pipeline"
while pgrep -f "pipeline_teacher_core_test.sh|pipeline_refine_dpo.sh|pipeline_efficiency_rpo.sh" >/dev/null; do sleep 60; done

step "drop teacher timeouts (16 workers on 1 GPU; the baseline ran 4 workers on 2 GPUs with none)"
cp $TRACES $TRACES.with-timeouts
"${PIN[@]}" python3 - $TRACES <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
kept = [r for r in rows if r.get("status") != "timeout"]
open(sys.argv[1], "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
print(f"dropped {len(rows) - len(kept)} timeouts")
PY

step "serve teacher"
CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve $MODEL --port 8001 --gpu-memory-utilization 0.92 --max-num-seqs 16 \
  --dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice > results/logs/serve-teacher-awq-8001.log 2>&1 &
wait_port 8001

step "rerun them with 4 workers"
"${PIN[@]}" uv run python eval/harness/run.py --label $EVAL --split test --subset eval/bench/testcases/tasks/core-test.tsv --k 4 --workers 4 \
  --set agent_repo=../equity-research-agent-2314fd7 generation.model=openai:$MODEL generation.base_url=http://localhost:8001/v1
"${PIN[@]}" uv run python eval/scoring/score.py results/$EVAL/test | tail -1
"${PIN[@]}" uv run python eval/core_report.py eval/bench/testcases/tasks/core-test.tsv results/$EVAL/test || step "core_report failed (non-fatal)"
"${PIN[@]}" training/.venv/bin/python training/stats.py results/core-test-4b-sft-core-2314fd7/test results/$EVAL/test || step "stats failed (non-fatal)"
stop_port 8001
step "done"
