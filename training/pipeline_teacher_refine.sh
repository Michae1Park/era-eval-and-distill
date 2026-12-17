#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V=~/miniconda3/envs/vllm_py311/bin/vllm
PIN=(taskset -c 16-31)
TASKS=eval/bench/testcases/tasks
BASE=Qwen/Qwen3.6-27B
TEACHER_AWQ=cyankiwi/Qwen3.6-27B-AWQ-INT4
TEACHER_EVAL=results/core-test-teacher-2314fd7/test
REFINE_EVAL=results/core-test-4b-refine-2314fd7/test
DATA=data/refine-core-k8-qwen36.jsonl
PROBE=data/probe-longest-qwen36.jsonl
RUN=training/runs/teacher-refine
EVAL=core-test-teacher-refine-2314fd7
TRACES=results/$EVAL/test/traces.jsonl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

step() { echo "[$(date '+%F %T')] $*"; }
wait_port() {
  local deadline=$((SECONDS + 1800))
  until curl -sf "localhost:$1/v1/models" >/dev/null; do
    if ((SECONDS > deadline)) || ! pgrep -f "vllm serve .*--port $1" >/dev/null; then
      step "server on port $1 did not come up; see results/logs/serve-teacher-refine-$1.log"
      exit 1
    fi
    sleep 10
  done
}
stop_port() {
  for pid in $(pgrep -f "vllm serve .*--port $1"); do kill "$pid" || true; done
  while pgrep -f "vllm serve .*--port $1" >/dev/null; do sleep 5; done
  sleep 10
}
snapshot() { "${PIN[@]}" training/.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$1', local_files_only=True))"; }
evaluate() {
  "${PIN[@]}" uv run python eval/harness/run.py --label $EVAL --split test --subset $TASKS/core-test.tsv --k 4 --workers "$1" \
    --set agent_repo=../equity-research-agent-2314fd7 generation.model=openai:teacher-refine generation.base_url=http://localhost:8001/v1
}

step "wait for steps 7-10 and the teacher timeout rerun"
while pgrep -f "pipeline_refine_dpo.sh|pipeline_efficiency_rpo.sh|pipeline_teacher_rerun_timeouts.sh" >/dev/null; do sleep 60; done

step "11a. memory probe: QLoRA 27B on the 8 longest rows"
(cd training && "${PIN[@]}" python3 - $DATA $PROBE <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
rows.sort(key=lambda r: len(json.dumps(r)), reverse=True)
open(sys.argv[2], "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:8]))
PY
)
MAXLEN=
for len in 24576 16384; do
  if (cd training && "${PIN[@]}" .venv/bin/python sft.py $PROBE --base $BASE --load-in-4bit --max-len $len --max-steps 1 \
      --no-merge --out runs/teacher-refine-probe-$len); then MAXLEN=$len; break; fi
  step "probe at max-len $len failed"
done
[[ -n $MAXLEN ]] || { step "QLoRA 27B does not fit at 16k: stopping"; exit 1; }
step "probe fits at max-len $MAXLEN"

step "11b. train teacher refinement (QLoRA, same recipe as step 7)"
test -s $RUN/adapter/adapter_model.safetensors || (cd training && "${PIN[@]}" .venv/bin/python sft.py $DATA --base $BASE \
  --load-in-4bit --max-len $MAXLEN --epochs 2 --lr 1e-4 --no-merge --out runs/teacher-refine)

step "11c. merge the adapter into the bf16 base, shard by shard"
test -s $RUN/merged/model.safetensors.index.json || CUDA_VISIBLE_DEVICES= "${PIN[@]}" training/.venv/bin/python \
  training/merge_lora.py --base "$(snapshot $BASE)" --adapter $RUN/adapter --out $RUN/merged

step "11d. AWQ int4 with the teacher's recipe"
test -s $RUN/awq/config.json || CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" training/quant/.venv/bin/python training/quant/quantize_awq.py --samples 128 \
  $RUN/merged --out $RUN/awq
cp "$(snapshot $TEACHER_AWQ)/chat_template.jinja" $RUN/awq/chat_template.jinja

step "12. eval the refined teacher on core-test (16 workers, then timeouts at 4, as for the teacher)"
CUDA_VISIBLE_DEVICES=0 "${PIN[@]}" $V serve $RUN/awq --served-model-name teacher-refine --port 8001 --gpu-memory-utilization 0.92 \
  --max-num-seqs 16 --dtype bfloat16 --max-model-len 32768 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice > results/logs/serve-teacher-refine-8001.log 2>&1 &
wait_port 8001
evaluate 16
cp $TRACES $TRACES.with-timeouts
"${PIN[@]}" python3 - $TRACES <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
kept = [r for r in rows if r.get("status") != "timeout"]
open(sys.argv[1], "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
print(f"dropped {len(rows) - len(kept)} timeouts")
PY
evaluate 4
"${PIN[@]}" uv run python eval/scoring/score.py results/$EVAL/test | tail -1
"${PIN[@]}" uv run python eval/core_report.py $TASKS/core-test.tsv results/$EVAL/test || step "core_report failed (non-fatal)"
"${PIN[@]}" training/.venv/bin/python training/stats.py $TEACHER_EVAL results/$EVAL/test || step "stats failed (non-fatal)"
"${PIN[@]}" training/.venv/bin/python training/stats.py $REFINE_EVAL results/$EVAL/test || step "stats failed (non-fatal)"
stop_port 8001
step "done"
