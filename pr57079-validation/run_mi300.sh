#!/usr/bin/env bash
# gfx942 (MI300X/MI325X) validation for the DSv4 MXFP4 MoE backend change
# (revive of vllm-project/vllm#57079). Run from the repo root of this branch:
#
#   MODEL=/path/to/DeepSeek-V4-Flash bash pr57079-validation/run_mi300.sh
#
# What it does, all sequentially (concurrent multi-GPU containers break RCCL init):
#   0. builds vllm-57079:patched = $IMG + oracle.patch applied to the installed vllm
#   1. runs the backend-selection unit tests inside the patched image
#   2. DSv4-Flash end to end, base vs patched, at TP1 and TP2+EP:
#        startup log backend line, GSM8K 1319q 5-shot, bench c=1 and c=16 (2048 in / 256 out)
#   3. optional gpt-oss arm (GPTOSS=/path/to/gpt-oss-20b) to confirm nothing else moved
#   4. prints a summary table (summarize.py)
#
# Env knobs:
#   MODEL       DSv4-Flash checkpoint dir (required)
#   IMG         base image (default vllm/vllm-openai-rocm:nightly)
#   GPUS_TP1    GPU for TP1 arms (default 0)
#   GPUS_TP2    GPUs for TP2 arms (default 0,1)
#   ARMS        subset to run, e.g. "tp1_base tp1_patch" (default: all DSv4 arms)
#   GPU_UTIL    --gpu-memory-utilization (default 0.92; Flash is ~149 GB of weights,
#               so TP1 on a 192 GB MI300X is tight -- if TP1 OOMs, rely on the TP2 arms)
#   GPTOSS      optional gpt-oss checkpoint dir
#   OUT         results dir (default ./pr57079-results)
#   HF_CACHE    host HF cache to mount (default ~/.cache/huggingface)
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
HERE=$REPO/pr57079-validation
: "${MODEL:?set MODEL=/path/to/DeepSeek-V4-Flash}"
IMG=${IMG:-vllm/vllm-openai-rocm:nightly}
PIMG=vllm-57079:patched
GPUS_TP1=${GPUS_TP1:-0}
GPUS_TP2=${GPUS_TP2:-0,1}
GPU_UTIL=${GPU_UTIL:-0.92}
OUT=${OUT:-$PWD/pr57079-results}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
ARMS=${ARMS:-"tp1_base tp1_patch tp2ep_base tp2ep_patch"}
PORT=${PORT:-8457}
mkdir -p "$OUT"
MODEL=$(readlink -f "$MODEL")

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

arch=$(rocminfo 2>/dev/null | grep -m1 -o 'gfx9[0-9a-f]*' || true)
log "host arch: ${arch:-unknown} (expect gfx942)"
[ "${arch:-}" = gfx942 ] || log "WARNING: not gfx942 -- the patch is a no-op elsewhere"

# ---- 0. images --------------------------------------------------------------
log "pulling $IMG"
docker pull "$IMG" >/dev/null || { log "pull failed"; exit 1; }
docker run --rm --entrypoint bash "$IMG" -c 'python -c "import vllm;print(vllm.__version__)"' | tee "$OUT/vllm_version.txt"
log "building $PIMG"
docker rm -f p57079-build >/dev/null 2>&1
docker run --name p57079-build -v "$HERE":/p:ro --entrypoint bash "$IMG" -c '
  set -e
  SP=$(python -c "import vllm,os;print(os.path.dirname(os.path.dirname(vllm.__file__)))")
  cd "$SP" && patch -p1 --forward < /p/oracle.patch
  grep -n "AITER_TRITON_MXFP4_BF16)" vllm/model_executor/layers/fused_moe/oracle/mxfp4.py' \
  || { log "oracle.patch did not apply to $IMG -- image too old/new; rebase needed"; docker rm -f p57079-build >/dev/null; exit 1; }
docker commit p57079-build "$PIMG" >/dev/null && docker rm -f p57079-build >/dev/null

DOCKER_GPU=(--device /dev/kfd --device /dev/dri --group-add video --ipc host --shm-size 32g --network host)

# ---- 1. unit tests ----------------------------------------------------------
log "selection unit tests (patched image, branch tests/)"
docker run --rm "${DOCKER_GPU[@]}" -e HIP_VISIBLE_DEVICES="$GPUS_TP1" -v "$REPO/tests":/t/tests:ro \
  --entrypoint bash "$PIMG" -c '
  pip install -q tblib >/dev/null 2>&1 || true
  cd /t && VLLM_ROCM_USE_AITER=1 python -m pytest -q -p no:cacheprovider -rf \
    tests/kernels/moe/test_mxfp4_dsv4_rocm_selection.py \
    tests/kernels/moe/test_moe_kernel_oracle.py 2>&1 | tail -8' | tee "$OUT/unit_tests.log"

# ---- 2/3. end to end ---------------------------------------------------------
# arm <name> <image> <gpus> <model_dir> "<serve args>"
arm() {
  local name=$1 img=$2 gpus=$3 model=$4 args=$5 d=$OUT/$1
  mkdir -p "$d"
  log "arm $name: $img gpus=$gpus"
  docker rm -f "p57079-$name" >/dev/null 2>&1
  # shellcheck disable=SC2086
  docker run -d --name "p57079-$name" "${DOCKER_GPU[@]}" -e HIP_VISIBLE_DEVICES="$gpus" \
    -e VLLM_ROCM_USE_AITER=1 -v "$model":"$model":ro -v "$HF_CACHE":/root/.cache/huggingface \
    "$img" "$model" --served-model-name m --port "$PORT" $args >/dev/null
  local t0; t0=$(date +%s)
  until curl -sf "localhost:$PORT/health" >/dev/null; do
    docker ps -q -f name="^p57079-$name$" | grep -q . || { log "$name: server died"; break; }
    (( $(date +%s) - t0 > 3600 )) && { log "$name: startup timeout"; break; }
    sleep 15
  done
  log "$name: startup $(( $(date +%s) - t0 ))s"
  docker logs "p57079-$name" > "$d/server.log" 2>&1
  grep -o "Using [A-Z0-9_]* Mxfp4 MoE backend" "$d/server.log" | sort | uniq -c > "$d/backend.txt"
  log "$name backend: $(tr -s ' \n' ' ' < "$d/backend.txt")"
  if curl -sf "localhost:$PORT/health" >/dev/null; then
    docker run --rm --network host -v "$REPO/tests":/src/tests:ro -v "$model":"$model":ro -v "$d":/out \
      --entrypoint bash "$img" -c "
      cd /tmp && python /src/tests/evals/gsm8k/gsm8k_eval.py --port $PORT --num-questions 1319 \
        --max-concurrency 64 --save-results /out/gsm8k.json 2>&1 | tail -6
      for c in 1 16; do
        vllm bench serve --backend vllm --base-url http://127.0.0.1:$PORT --model m --tokenizer $model \
          --dataset-name random --random-input-len 2048 --random-output-len 256 \
          --num-prompts \$((c*8)) --max-concurrency \$c --ignore-eos \
          --save-result --result-dir /out --result-filename bench_c\$c.json 2>&1 \
          | grep -E 'Output token throughput|Mean TPOT|Mean TTFT'
      done" > "$d/client.log" 2>&1
    cat "$d/client.log" | tee -a "$OUT/run.log"
  fi
  docker logs "p57079-$name" > "$d/server.log" 2>&1
  docker rm -f "p57079-$name" >/dev/null 2>&1
}

DSV4="--tokenizer-mode deepseek_v4 --max-model-len 8192 --block-size 256 --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype=fp8 --max-num-seqs 64 --gpu-memory-utilization $GPU_UTIL"
for a in $ARMS; do
  case $a in
    tp1_base)    arm tp1_base    "$IMG"  "$GPUS_TP1" "$MODEL" "$DSV4" ;;
    tp1_patch)   arm tp1_patch   "$PIMG" "$GPUS_TP1" "$MODEL" "$DSV4" ;;
    tp2ep_base)  arm tp2ep_base  "$IMG"  "$GPUS_TP2" "$MODEL" "$DSV4 -tp 2 --enable-expert-parallel" ;;
    tp2ep_patch) arm tp2ep_patch "$PIMG" "$GPUS_TP2" "$MODEL" "$DSV4 -tp 2 --enable-expert-parallel" ;;
    *) log "unknown arm $a" ;;
  esac
done
if [ -n "${GPTOSS:-}" ]; then
  G=$(readlink -f "$GPTOSS")
  arm gptoss_base  "$IMG"  "$GPUS_TP1" "$G" "--max-model-len 8192 --gpu-memory-utilization 0.85"
  arm gptoss_patch "$PIMG" "$GPUS_TP1" "$G" "--max-model-len 8192 --gpu-memory-utilization 0.85"
fi

# ---- 4. summary ---------------------------------------------------------------
python3 "$HERE/summarize.py" "$OUT" | tee "$OUT/summary.md"
log "done -> $OUT"
