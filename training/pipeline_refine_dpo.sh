#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
TASKS=eval/bench/testcases/tasks
SFT_EVAL=results/core-test-4b-sft-core-2314fd7/test
REFINE=training/runs/core-refine
REFINE_EVAL=core-test-4b-refine-2314fd7
SAMPLE=core-4b-refine-k4-2314fd7
TOPUP=core-4b-refine-k32-topup-2314fd7
DPO=training/runs/core-refine-dpo
DPO_EVAL=core-test-4b-refine-dpo-2314fd7
AGENT_REPO=../equity-research-agent-2314fd7
AGENT=(agent_repo=$AGENT_REPO device=cuda)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SERVE=(--dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}'
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice --max-num-seqs 16 --gpu-memory-utilization 0.40)

step() { echo "[$(date '+%F %T')] $*"; }
stop_port() {
  for pid in $(pgrep -f "vllm serve .*--port $1"); do kill "$pid" || true; done
  while pgrep -f "vllm serve .*--port $1" >/dev/null; do sleep 5; done
  sleep 10
}
wait_port() {
  local deadline=$((SECONDS + 1200))
  until curl -sf "localhost:$1/v1/models" >/dev/null; do
    if ((SECONDS > deadline)) || ! pgrep -f "vllm serve .*--port $1" >/dev/null; then
      step "server on port $1 did not come up; see results/logs/serve-*-$1.log"
      exit 1
    fi
    sleep 10
  done
}
check_traces() {
  python3 - "$1" <<'PY'
import json, sys
bad = [t for t in map(json.loads, open(sys.argv[1])) if t.get("status") not in (None, "ok", "timeout")
       and any(k in t.get("error", "") for k in ("OutOfMemoryError", "CUDA", "cuda"))]
if bad:
    print(f"{len(bad)} runs failed with GPU errors, e.g. {bad[0]['task_id']}: {bad[0]['error'][:200]}")
    sys.exit(1)
PY
}
pick_retrieval_device() {
  if "${PIN[@]}" uv run python training/check_gpu_retrieval.py --agent-repo $AGENT_REPO; then
    AGENT=(agent_repo=$AGENT_REPO device=cuda)
  else
    step "retrieval does not fit on the GPU next to the server: falling back to CPU retrieval"
    AGENT=(agent_repo=$AGENT_REPO device=cpu)
  fi
}
serve() {
  CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve "$1/merged" --served-model-name "$2" --port 8005 "${SERVE[@]}" \
    > "results/logs/serve-$2-8005.log" 2>&1 &
  wait_port 8005
}
evaluate() {
  "${PIN[@]}" uv run python eval/harness/run.py --label "$1" --split test --subset $TASKS/core-test.tsv --k 4 --workers 16 \
    --set "${AGENT[@]}" generation.model=openai:$2 generation.base_url=http://localhost:8005/v1
  check_traces "results/$1/test/traces.jsonl"
  "${PIN[@]}" uv run python eval/scoring/score.py "results/$1/test" | tail -1
  "${PIN[@]}" uv run python eval/core_report.py $TASKS/core-test.tsv "results/$1/test" || step "core_report failed (non-fatal)"
}

step "wait for the teacher core-test eval"
while pgrep -f "pipeline_teacher_core_test.sh" >/dev/null; do sleep 60; done
stop_port 8001

step "7. train refinement (SFT on teacher fixes + replay)"
test -s $REFINE/merged/config.json || (cd training && "${PIN[@]}" .venv/bin/python sft.py data/refine-core-k8.jsonl \
  --base runs/core-sft/merged --out runs/core-refine --max-len 32768 --epochs 2 --lr 1e-4)

step "8. eval refined 4B on core-test"
serve $REFINE core-refine
pick_retrieval_device
evaluate $REFINE_EVAL core-refine
"${PIN[@]}" training/.venv/bin/python training/stats.py $SFT_EVAL results/$REFINE_EVAL/test || step "stats failed (non-fatal)"

step "9a. sample refined 4B on core, k=4, with telemetry"
mkdir -p results/$SAMPLE
ERA_TELEMETRY=1 ERA_TELEMETRY_DB=$ROOT/results/$SAMPLE/telemetry.db "${PIN[@]}" uv run python eval/harness/run.py \
  --label $SAMPLE --split dev --subset $TASKS/core.tsv --k 4 --workers 16 \
  --set "${AGENT[@]}" generation.model=openai:core-refine generation.base_url=http://localhost:8005/v1
check_traces results/$SAMPLE/dev/traces.jsonl
"${PIN[@]}" uv run python eval/scoring/score.py results/$SAMPLE/dev | tail -1

step "9a+. top up tasks with both passing and failing runs to k=32"
python3 - results/$SAMPLE/dev/scores.jsonl results/mixed-tasks-refine-k4.tsv <<'PY'
import json, sys
from collections import defaultdict
runs = defaultdict(list)
for s in map(json.loads, open(sys.argv[1])):
    if s["pass"] is not None:
        runs[s["task_id"]].append(bool(s["pass"]))
mixed = sorted(t for t, v in runs.items() if any(v) and not all(v))
open(sys.argv[2], "w").write("task_id\n" + "".join(f"{t}\n" for t in mixed))
print(f"{len(mixed)} mixed tasks")
PY
mkdir -p results/$TOPUP
ERA_TELEMETRY=1 ERA_TELEMETRY_DB=$ROOT/results/$TOPUP/telemetry.db "${PIN[@]}" uv run python eval/harness/run.py \
  --label $TOPUP --split dev --subset results/mixed-tasks-refine-k4.tsv --k 28 --workers 16 \
  --set "${AGENT[@]}" generation.model=openai:core-refine generation.base_url=http://localhost:8005/v1
check_traces results/$TOPUP/dev/traces.jsonl
"${PIN[@]}" uv run python eval/scoring/score.py results/$TOPUP/dev | tail -1
stop_port 8005

step "9b. passing vs failing pairs from the refined model's own runs"
(cd training && CUDA_VISIBLE_DEVICES= "${PIN[@]}" .venv/bin/python build_rs_dpo.py ../results/$SAMPLE/dev ../results/$TOPUP/dev --out data/dpo-refine.jsonl)
(cd training && python3 filter_dpo.py data/dpo-refine.jsonl --out data/dpo-refine-filtered.jsonl)

step "9c. train DPO"
test -s $DPO/merged/config.json || (cd training && "${PIN[@]}" .venv/bin/python dpo.py data/dpo-refine-filtered.jsonl \
  --base runs/core-refine/merged --out runs/core-refine-dpo --epochs 3 --sft-weight 1.0)

step "10. eval DPO on core-test"
serve $DPO core-refine-dpo
evaluate $DPO_EVAL core-refine-dpo
"${PIN[@]}" training/.venv/bin/python training/stats.py results/$REFINE_EVAL/test results/$DPO_EVAL/test || step "stats failed (non-fatal)"
"${PIN[@]}" training/.venv/bin/python training/stats.py $SFT_EVAL results/$DPO_EVAL/test || step "stats failed (non-fatal)"
stop_port 8005
step "done"
