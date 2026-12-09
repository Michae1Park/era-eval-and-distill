#!/usr/bin/env bash
set -euo pipefail
preset=${1:?usage: eval/serve.sh <preset> [port]}
port=${2:-8002}
here=$(cd "$(dirname "$0")/.." && pwd)
agent=$here/../equity-research-agent
VLLM_BIN=${VLLM_BIN:-$(command -v vllm || echo ~/miniconda3/envs/vllm_py311/bin/vllm)}
cpus=$(sed -n 's/^ERA_CPUSET=//p' "$agent/.env" 2>/dev/null || true)
pin=(); [[ -n "$cpus" ]] && pin=(taskset -c "$cpus")
case "$preset" in
  phi-4)
    exec "${pin[@]}" "$VLLM_BIN" serve microsoft/phi-4 --port "$port" --gpu-memory-utilization 0.9 \
      --max-model-len 16384 --enable-prefix-caching ;;
  qwen3.6-27b-int4)
    CUDA_VISIBLE_DEVICES=${GPUS:-0,1} exec "${pin[@]}" "$VLLM_BIN" serve cyankiwi/Qwen3.6-27B-AWQ-INT4 --port "$port" \
      --tensor-parallel-size 2 --dtype bfloat16 --attention-backend FLASH_ATTN --gpu-memory-utilization 0.93 \
      --max-model-len ${MAX_LEN:-118784} --max-num-seqs 4 --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
      --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice \
      --reasoning-config '{"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}' ;;
  qwen3.5-4b)
    CUDA_VISIBLE_DEVICES=${GPUS:-2} exec "${pin[@]}" "$VLLM_BIN" serve Qwen/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B --port "$port" \
      --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 32768 --max-num-seqs 4 --no-enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' --tool-call-parser qwen3_coder --reasoning-parser qwen3 --enable-auto-tool-choice ;;
  gemma-4-12b-qat)
    CUDA_VISIBLE_DEVICES=${GPUS:-2} exec "${pin[@]}" "$VLLM_BIN" serve google/gemma-4-12B-it-qat-w4a16-ct --port "$port" \
      --gpu-memory-utilization 0.9 --max-model-len 16384 --max-num-seqs 4 --no-enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"audio":0}' ;;
  gpt-oss-20b-16gb)
    CUDA_VISIBLE_DEVICES=${GPUS:-2} exec "${pin[@]}" "$VLLM_BIN" serve openai/gpt-oss-20b --port "$port" \
      --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 2 --enforce-eager --no-enable-prefix-caching \
      --reasoning-parser openai_gptoss ;;
  *)
    PORT=$port JUDGE_PORT=$port JUDGE_GPU_UTIL=0.9 exec "$agent/scripts/serve_vllm.sh" "$preset" ;;
esac
