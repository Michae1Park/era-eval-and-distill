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
  "${PIN[@]}" python3 - "$1" <<'PY'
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

step "9b. efficiency pairs from the refined model's own runs (passing branch vs a slower, not more correct one; calls only)"
(cd training && CUDA_VISIBLE_DEVICES= "${PIN[@]}" .venv/bin/python build_rs_dpo.py ../results/$SAMPLE/dev ../results/$TOPUP/dev \
  --objective efficiency --calls-only --min-total 2 --min-gap 2 --min-ratio 1.3 --out data/dpo-refine-eff.jsonl)
(cd training && "${PIN[@]}" python3 filter_dpo.py data/dpo-refine-eff.jsonl --out data/dpo-refine-eff-filtered.jsonl)

step "9c. train RPO on efficiency pairs: A (lr 5e-5, 3 epochs) and B (lr 5e-6, 12 epochs)"
train_rpo() {
  test -s training/runs/$1/merged/config.json || (cd training && "${PIN[@]}" .venv/bin/python dpo.py data/dpo-refine-eff-filtered.jsonl \
    --base runs/core-refine/merged --out runs/$1 --lr $2 --epochs $3 --sft-weight 1.0)
}
train_rpo core-refine-rpo-eff-a 5e-5 3
train_rpo core-refine-rpo-eff-b 5e-6 12

retrieval_picked=
for variant in a b; do
  step "10$variant. eval RPO $variant on core-test"
  serve training/runs/core-refine-rpo-eff-$variant core-refine-rpo-eff-$variant
  [[ -n $retrieval_picked ]] || { pick_retrieval_device; retrieval_picked=1; }
  evaluate core-test-4b-refine-rpo-eff-$variant-2314fd7 core-refine-rpo-eff-$variant
  "${PIN[@]}" training/.venv/bin/python training/stats.py results/$REFINE_EVAL/test results/core-test-4b-refine-rpo-eff-$variant-2314fd7/test \
    || step "stats failed (non-fatal)"
  stop_port 8005
done
step "done"
