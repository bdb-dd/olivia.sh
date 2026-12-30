#!/bin/bash
#SBATCH --job-name=vllm-server
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
# Bounded host memory: NOT --mem=0, which reserves the whole node (~808G) and
# prevents 1-GPU jobs from backfilling onto partially-used nodes.
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=logs/vllm_server_%j.log
#SBATCH --error=logs/vllm_server_%j.log

# =============================================================================
# Run 1..E co-located PrismML llama-server endpoints on a SINGLE Olivia GH200
# Target: LoyalAI/Loyal-Puli-1.5-30B (PTQ1_G packed ternary GGUF, ~7.6 GB)
# Workload: Multi-turn warm-prefix agentic decode at up to 131,072 context
#
# Key features:
#   - Spawns NUM_ENDPOINTS (E) independent llama-server processes sharing 1 GPU
#   - Optional CUDA MPS (ENABLE_MPS=1) with job-scoped pipe/log dirs & clean exit
#   - Unified KV cache + per-slot 131K cap + SWA checkpoints (-ctxcp 32) so
#     hybrid 39-SWA/13-full Muse Glimmer 1.5 gets true warm-prefix hits
#   - Optional prefix-sticky intra-job proxy on :8000 (backends on :8100..8100+E-1)
#     so multi-turn agent sessions stay pinned to their warm KV cache
# =============================================================================

set -euo pipefail

mkdir -p "${WORKDIR:-$PWD}/logs"

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

CONTAINER_DIR="${CONTAINER_DIR:-}"
CONTAINER="${CONTAINER:-llamacpp-prism-1-sandbox}"
MODEL="${MODEL:-}"
MODEL_GGUF="${MODEL_GGUF:-}"
HF_CACHE="${HF_HOME:-${HF_CACHE:-}}"

# Multi-endpoint topology on 1 GH200
# Measured sweet spot at ~119K warm-prefix agentic decode (jobs 3488869/3493856):
#   PTQ1_G switches mmvq -> mmq at C=5 (-41% agg, -63% decode), so C=4 is the
#   hard per-endpoint ceiling for fast decode. Default E=2 x C=4 (N=8, MPS=1,
#   f16 KV, -no-kvu, -ub 512) delivers 202.6 tok/s agg / 37.8 tok/s decode /
#   6.4s p95 TTFT in 43 GiB VRAM (+56% agg vs E=1xC=8). Override to E=4 C=4
#   (N=16, 203.1 tok/s, 20.0/stream, 72 GiB) or E=1 C=4 (N=4, 67.2/stream).
NUM_ENDPOINTS="${NUM_ENDPOINTS:-2}"
CONCURRENCY_PER_ENDPOINT="${CONCURRENCY_PER_ENDPOINT:-4}"
CTX_PER_SLOT="${CTX_PER_SLOT:-131072}"
# Default: give every slot a full CTX_PER_SLOT budget (zero eviction under load).
# Override TOTAL_CTX explicitly to test unified-KV oversubscription.
TOTAL_CTX="${TOTAL_CTX:-$((CONCURRENCY_PER_ENDPOINT * CTX_PER_SLOT))}"

# KV cache, SWA checkpoints, batching, and Grace RAM prompt cache
# Stage 3 measured on GH200 (E=1, C=8 @ 119K warm-prefix):
#   -no-kvu (KV_UNIFIED=0) beats -kvu by +61% tok/s & 3.3x lower p95 TTFT
#   f16 KV beats q8_0 by +19% tok/s (switch to q8_0 only when >32-47 slots @ 131K)
#   -ub 512 beats -ub 2048 by +8% tok/s & -3.1 GiB VRAM under concurrent deltas
KV_CACHE_TYPE="${KV_CACHE_TYPE:-f16}"            # f16 (~1.70 GiB/131K, fastest) or q8_0 (~0.90 GiB/131K)
KV_UNIFIED="${KV_UNIFIED:-0}"                    # 0 = -no-kvu (partitioned per-slot, +61% faster), 1 = -kvu
SWA_CHECKPOINTS="${SWA_CHECKPOINTS:-32}"         # Critical for 39 SWA layers in multi-turn agentic loops
CACHE_RAM_MIB="${CACHE_RAM_MIB:-0}"              # 0 isolates pure HBM; raise (e.g. 64000) for Grace RAM spill
BATCH_SIZE="${BATCH_SIZE:-4096}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"                # 512 wins concurrent delta-prefill + decode & saves ~3 GiB/ep
SLOT_PROMPT_SIMILARITY="${SLOT_PROMPT_SIMILARITY:-0.10}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-loyal-puli-1.5-30b}"

# Ports & sticky proxy
PORT="${PORT:-8000}"                             # External port (proxy when E>1, or direct server when E=1)
BASE_BACKEND_PORT="${BASE_BACKEND_PORT:-8100}"   # Backend ports 8100..8100+E-1 when E>1 or proxy enabled
HOST="${LLAMACPP_BIND_HOST:-0.0.0.0}"
# auto -> enable sticky proxy on :8000 whenever NUM_ENDPOINTS > 1
ENABLE_STICKY_PROXY="${ENABLE_STICKY_PROXY:-auto}"
STICKY_PROXY_SCRIPT="${STICKY_PROXY_SCRIPT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/llamacpp_sticky_proxy.py}"

# CUDA MPS (multi-process concurrent kernel execution on Hopper SMs).
# Olivia GH200 GPUs run in Exclusive_Process compute mode, so E > 1 REQUIRES MPS.
# auto -> 1 whenever NUM_ENDPOINTS > 1, 0 when NUM_ENDPOINTS == 1.
ENABLE_MPS="${ENABLE_MPS:-auto}"
MPS_ACTIVE_THREAD_PERCENTAGE="${MPS_ACTIVE_THREAD_PERCENTAGE:-}" # optional per-client SM cap (e.g. 50)

# Startup & threading
STAGGER_LOAD="${STAGGER_LOAD:-1}"                # Wait for each endpoint's /health before starting next
READY_TIMEOUT_S="${READY_TIMEOUT_S:-300}"
TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-16}"
THREADS_PER_EP="${THREADS_PER_EP:-}"
if [[ -z "${THREADS_PER_EP}" ]]; then
    THREADS_PER_EP=$(( TOTAL_CPUS / NUM_ENDPOINTS ))
    (( THREADS_PER_EP < 2 )) && THREADS_PER_EP=2
fi
EXTRA_LLAMACPP_ARGS="${EXTRA_LLAMACPP_ARGS:-}"

# Sampling defaults (from Loyal-Puli-1.5-30B generation_config.json)
LLAMACPP_TEMP="${LLAMACPP_TEMP:-1.0}"
LLAMACPP_TOP_P="${LLAMACPP_TOP_P:-0.95}"
LLAMACPP_TOP_K="${LLAMACPP_TOP_K:-64}"
LLAMACPP_MIN_P="${LLAMACPP_MIN_P:-0.0}"

# -----------------------------------------------------------------------------
# Validation & Path Resolution
# -----------------------------------------------------------------------------

if [[ -z "${CONTAINER_DIR}" ]]; then
    echo "Error: CONTAINER_DIR is not set." >&2
    exit 1
fi

if [[ "${CONTAINER}" == /* ]]; then
    CONTAINER_PATH="${CONTAINER}"
else
    CONTAINER_PATH="${CONTAINER_DIR}/${CONTAINER}"
fi
if [[ ! -d "${CONTAINER_PATH}" && ! -f "${CONTAINER_PATH}" ]]; then
    echo "Error: Container not found: ${CONTAINER_PATH}" >&2
    echo "Build it first with: QOS=devel ./olivia.sh build puli" >&2
    exit 1
fi

# Resolve MODEL_GGUF: explicit MODEL_GGUF > explicit .gguf in MODEL > standard staged paths
resolve_model_gguf() {
    if [[ -n "${MODEL_GGUF}" ]]; then
        if [[ -f "${MODEL_GGUF}" ]]; then
            echo "${MODEL_GGUF}"
            return 0
        fi
        echo "Error: MODEL_GGUF does not exist: ${MODEL_GGUF}" >&2
        return 1
    fi

    if [[ -n "${MODEL}" && "${MODEL}" == *.gguf && -f "${MODEL}" ]]; then
        echo "${MODEL}"
        return 0
    fi

    local candidates=()
    if [[ -n "${HF_CACHE}" ]]; then
        local hf_parent
        hf_parent="$(dirname "${HF_CACHE}")"
        candidates+=(
            "${hf_parent}/models/loyal-puli-1.5-30b-ptq1g/Loyal-Puli-1.5-30B-PTQ1G.gguf"
            "${HF_CACHE}/models/loyal-puli-1.5-30b-ptq1g/Loyal-Puli-1.5-30B-PTQ1G.gguf"
        )
        # Also check HF hub cache if prefetched from OmarAlaaeldein/Loyal-Puli-1.5-30B-PTQ1G-GGUF
        local snap
        for snap in "${HF_CACHE}"/hub/models--OmarAlaaeldein--Loyal-Puli-1.5-30B-PTQ1G-GGUF/snapshots/*/*.gguf; do
            [[ -f "${snap}" ]] && candidates+=("${snap}")
        done
    fi
    candidates+=(
        "${CONTAINER_DIR}/models/Loyal-Puli-1.5-30B-PTQ1G.gguf"
    )

    local c
    for c in "${candidates[@]}"; do
        if [[ -f "${c}" ]]; then
            echo "${c}"
            return 0
        fi
    done

    echo "Error: Could not find Loyal-Puli-1.5-30B-PTQ1G.gguf." >&2
    echo "Set MODEL_GGUF=/path/to/Loyal-Puli-1.5-30B-PTQ1G.gguf or stage it on the login node:" >&2
    echo "  mkdir -p \$(dirname \"\$HF_HOME\")/models/loyal-puli-1.5-30b-ptq1g" >&2
    echo "  hf download OmarAlaaeldein/Loyal-Puli-1.5-30B-PTQ1G-GGUF Loyal-Puli-1.5-30B-PTQ1G.gguf \\" >&2
    echo "    --local-dir \$(dirname \"\$HF_HOME\")/models/loyal-puli-1.5-30b-ptq1g" >&2
    return 1
}

MODEL_GGUF="$(resolve_model_gguf)"
# Dereference HF-cache symlinks (snapshots/<rev>/*.gguf -> ../../blobs/<hash>)
# so the Singularity bind mount always includes the actual target file.
MODEL_GGUF="$(readlink -f "${MODEL_GGUF}")"
MODEL_DIR="$(dirname "${MODEL_GGUF}")"

# Resolve proxy & MPS modes
USE_STICKY_PROXY=0
if [[ "${ENABLE_STICKY_PROXY}" == "1" ]]; then
    USE_STICKY_PROXY=1
elif [[ "${ENABLE_STICKY_PROXY}" == "auto" && "${NUM_ENDPOINTS}" -gt 1 ]]; then
    USE_STICKY_PROXY=1
fi

if [[ "${ENABLE_MPS}" == "auto" ]]; then
    if [[ "${NUM_ENDPOINTS}" -gt 1 ]]; then
        ENABLE_MPS=1
    else
        ENABLE_MPS=0
    fi
fi

if [[ "${USE_STICKY_PROXY}" == "1" && ! -f "${STICKY_PROXY_SCRIPT}" ]]; then
    echo "Error: ENABLE_STICKY_PROXY resolved to ON, but proxy script not found: ${STICKY_PROXY_SCRIPT}" >&2
    echo "Deploy it alongside run_llamacpp_server.sh, or set ENABLE_STICKY_PROXY=0." >&2
    exit 1
fi

# Preserve SLURM's 1-GPU assignment
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Compute nodes inherit an http_proxy (squid) that breaks localhost health checks.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

echo "=============================================="
echo "PrismML llama-server (PTQ1_G) on Single GH200"
echo "=============================================="
echo "  Node:             $(hostname)"
echo "  Job ID:           ${SLURM_JOB_ID:-local}"
echo "  GPU:              CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "  Container:        ${CONTAINER_PATH}"
echo "  Model GGUF:       ${MODEL_GGUF}"
echo "  Served alias:     ${SERVED_MODEL_NAME}"
echo "  Endpoints (E):    ${NUM_ENDPOINTS}"
echo "  Slots/ep (C):     ${CONCURRENCY_PER_ENDPOINT}  (total N=$((NUM_ENDPOINTS * CONCURRENCY_PER_ENDPOINT)))"
echo "  Ctx/slot:         ${CTX_PER_SLOT}  (total_ctx/ep=${TOTAL_CTX})"
echo "  KV cache type:    ${KV_CACHE_TYPE} (unified=${KV_UNIFIED})"
echo "  SWA checkpoints:  ${SWA_CHECKPOINTS}"
echo "  Grace RAM cache:  ${CACHE_RAM_MIB} MiB/ep"
echo "  Batch / uBatch:   ${BATCH_SIZE} / ${UBATCH_SIZE}"
echo "  Threads/ep:       ${THREADS_PER_EP} (of ${TOTAL_CPUS} CPUs)"
echo "  CUDA MPS:         ${ENABLE_MPS}"
echo "  Sticky proxy:     ${USE_STICKY_PROXY} (port ${PORT})"
echo "=============================================="
echo ""

nvidia-smi --query-gpu=index,name,memory.used,memory.total,compute_cap --format=csv || true
echo ""

# -----------------------------------------------------------------------------
# Cleanup trap: terminate all llama-server processes, proxy, and CUDA MPS
# -----------------------------------------------------------------------------

SERVER_PIDS=()
PROXY_PID=""
MPS_STARTED=0
MPS_PIPE_DIR=""
MPS_LOG_DIR=""

cleanup() {
    local rc=$?
    echo ""
    echo "[cleanup] Shutting down (exit code ${rc})..."
    if [[ -n "${PROXY_PID}" ]] && kill -0 "${PROXY_PID}" 2>/dev/null; then
        kill "${PROXY_PID}" 2>/dev/null || true
    fi
    local pid
    for pid in "${SERVER_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && kill "${pid}" 2>/dev/null || true
    done
    sleep 2
    for pid in "${SERVER_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && kill -9 "${pid}" 2>/dev/null || true
    done
    if [[ "${MPS_STARTED}" == "1" && -n "${MPS_PIPE_DIR}" ]]; then
        echo "[cleanup] Stopping CUDA MPS daemon..."
        CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}" CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIR}" \
            nvidia-cuda-mps-control <<< "quit" 2>/dev/null || true
        rm -rf "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}" 2>/dev/null || true
    fi
    echo "[cleanup] Done."
}
trap cleanup EXIT INT TERM

# -----------------------------------------------------------------------------
# Optional CUDA MPS startup (fail loudly if requested and unavailable)
# -----------------------------------------------------------------------------

SING_BINDS=("${MODEL_DIR}:${MODEL_DIR}:ro")
SING_ENVS=("OMP_NUM_THREADS=${THREADS_PER_EP}")

if [[ "${ENABLE_MPS}" == "1" ]]; then
    if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
        echo "FATAL: ENABLE_MPS=1 requested, but nvidia-cuda-mps-control is not in PATH on $(hostname)." >&2
        echo "Re-run with ENABLE_MPS=0 if MPS is unavailable on this partition." >&2
        exit 1
    fi
    MPS_PIPE_DIR="/tmp/mps_pipe_${SLURM_JOB_ID:-$$}"
    MPS_LOG_DIR="/tmp/mps_log_${SLURM_JOB_ID:-$$}"
    mkdir -p "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}"
    export CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}"
    export CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIR}"
    if [[ -n "${MPS_ACTIVE_THREAD_PERCENTAGE}" ]]; then
        export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${MPS_ACTIVE_THREAD_PERCENTAGE}"
    fi

    echo "[mps] Starting CUDA MPS daemon (pipe=${MPS_PIPE_DIR})..."
    if ! nvidia-cuda-mps-control -d; then
        echo "FATAL: nvidia-cuda-mps-control -d failed on $(hostname). Refusing to run mislabelled MPS=1." >&2
        exit 1
    fi
    MPS_STARTED=1
    sleep 1
    # Verify MPS control pipe responds before spawning servers
    if ! echo "get_default_active_thread_percentage" | nvidia-cuda-mps-control >/dev/null 2>&1; then
        echo "FATAL: CUDA MPS daemon did not respond to control query." >&2
        exit 1
    fi
    echo "[mps] CUDA MPS daemon active."
    SING_BINDS+=("${MPS_PIPE_DIR}:${MPS_PIPE_DIR}")
    SING_ENVS+=("CUDA_MPS_PIPE_DIRECTORY=${MPS_PIPE_DIR}")
    if [[ -n "${MPS_ACTIVE_THREAD_PERCENTAGE}" ]]; then
        SING_ENVS+=("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${MPS_ACTIVE_THREAD_PERCENTAGE}")
    fi
fi

# -----------------------------------------------------------------------------
# Launch E llama-server instances
# -----------------------------------------------------------------------------

wait_for_health() {
    local port="$1"
    local pid="$2"
    local label="$3"
    local deadline=$(( $(date +%s) + READY_TIMEOUT_S ))

    while (( $(date +%s) < deadline )); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "FATAL: ${label} (pid=${pid}, port=${port}) exited before becoming healthy!" >&2
            return 1
        fi
        local code
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:${port}/health" 2>/dev/null || echo "000")
        if [[ "${code}" == "200" ]]; then
            return 0
        fi
        sleep 2
    done
    echo "FATAL: ${label} on port ${port} did not become healthy within ${READY_TIMEOUT_S}s" >&2
    return 1
}

BACKEND_PORTS=()
BACKEND_LOGS=()
JOB_TAG="${SLURM_JOB_ID:-local_$$}"

# Build bind/env flags for Singularity
SING_ARGS=(--nv)
for b in "${SING_BINDS[@]}"; do
    SING_ARGS+=(--bind "${b}")
done
for e in "${SING_ENVS[@]}"; do
    SING_ARGS+=(--env "${e}")
done

for (( i=0; i<NUM_ENDPOINTS; i++ )); do
    if [[ "${NUM_ENDPOINTS}" == "1" && "${USE_STICKY_PROXY}" == "0" ]]; then
        ep_port="${PORT}"
    else
        ep_port=$(( BASE_BACKEND_PORT + i ))
    fi
    ep_log="${WORKDIR:-$PWD}/logs/llamacpp_${JOB_TAG}_ep${i}.log"
    BACKEND_PORTS+=("${ep_port}")
    BACKEND_LOGS+=("${ep_log}")

    LLAMA_CMD=(
        llama-server
        -m "${MODEL_GGUF}"
        --alias "${SERVED_MODEL_NAME}"
        --host "${HOST}"
        --port "${ep_port}"
        -ngl 99
        --load-mode none
        -fa on
        -ctk "${KV_CACHE_TYPE}"
        -ctv "${KV_CACHE_TYPE}"
        -np "${CONCURRENCY_PER_ENDPOINT}"
        -c "${TOTAL_CTX}"
        -ctxcp "${SWA_CHECKPOINTS}"
        --cache-ram "${CACHE_RAM_MIB}"
        -sps "${SLOT_PROMPT_SIMILARITY}"
        -b "${BATCH_SIZE}"
        -ub "${UBATCH_SIZE}"
        -t "${THREADS_PER_EP}"
        --jinja
        --metrics
        --temp "${LLAMACPP_TEMP}"
        --top-p "${LLAMACPP_TOP_P}"
        --top-k "${LLAMACPP_TOP_K}"
        --min-p "${LLAMACPP_MIN_P}"
    )
    if [[ "${KV_UNIFIED}" == "1" ]]; then
        LLAMA_CMD+=(-kvu --kv-unified-per-slot "${CTX_PER_SLOT}")
    else
        LLAMA_CMD+=(-no-kvu)
    fi
    if [[ -n "${EXTRA_LLAMACPP_ARGS}" ]]; then
        # Intentional word-splitting for extra flags
        # shellcheck disable=SC2206
        LLAMA_CMD+=(${EXTRA_LLAMACPP_ARGS})
    fi

    echo "[ep${i}] Launching on port ${ep_port} (log: ${ep_log})"
    if [[ "${i}" == "0" ]]; then
        echo "[ep0] Command: ${LLAMA_CMD[*]}"
    fi

    singularity exec "${SING_ARGS[@]}" "${CONTAINER_PATH}" "${LLAMA_CMD[@]}" >"${ep_log}" 2>&1 &
    ep_pid=$!
    SERVER_PIDS+=("${ep_pid}")

    if [[ "${STAGGER_LOAD}" == "1" ]]; then
        if ! wait_for_health "${ep_port}" "${ep_pid}" "ep${i}"; then
            echo "--- tail ${ep_log} ---" >&2
            tail -n 60 "${ep_log}" >&2 || true
            exit 1
        fi
        echo "[ep${i}] READY on http://$(hostname):${ep_port}"
    fi
done

# If not staggered, wait for all endpoints now
if [[ "${STAGGER_LOAD}" != "1" ]]; then
    for (( i=0; i<NUM_ENDPOINTS; i++ )); do
        if ! wait_for_health "${BACKEND_PORTS[$i]}" "${SERVER_PIDS[$i]}" "ep${i}"; then
            echo "--- tail ${BACKEND_LOGS[$i]} ---" >&2
            tail -n 60 "${BACKEND_LOGS[$i]}" >&2 || true
            exit 1
        fi
        echo "[ep${i}] READY on http://$(hostname):${BACKEND_PORTS[$i]}"
    done
fi

# -----------------------------------------------------------------------------
# Optional prefix-sticky proxy on PORT (8000) -> backend ports (8100..8100+E-1)
# -----------------------------------------------------------------------------

BACKEND_URLS=""
for p in "${BACKEND_PORTS[@]}"; do
    BACKEND_URLS+="${BACKEND_URLS:+,}http://127.0.0.1:${p}"
done

if [[ "${USE_STICKY_PROXY}" == "1" ]]; then
    PROXY_LOG="${WORKDIR:-$PWD}/logs/llamacpp_${JOB_TAG}_proxy.log"
    echo ""
    echo "[proxy] Starting prefix-sticky proxy on ${HOST}:${PORT} -> ${BACKEND_URLS}"
    python3 "${STICKY_PROXY_SCRIPT}" \
        --host "${HOST}" \
        --port "${PORT}" \
        --backends "${BACKEND_URLS}" \
        >"${PROXY_LOG}" 2>&1 &
    PROXY_PID=$!

    if ! wait_for_health "${PORT}" "${PROXY_PID}" "sticky-proxy"; then
        echo "--- tail ${PROXY_LOG} ---" >&2
        tail -n 40 "${PROXY_LOG}" >&2 || true
        exit 1
    fi
    echo "[proxy] READY on http://$(hostname):${PORT}"
fi

# -----------------------------------------------------------------------------
# Ready banner + GPU memory snapshot + liveness watchdog
# -----------------------------------------------------------------------------

NODE_NAME="$(hostname)"
DIRECT_URLS=""
for p in "${BACKEND_PORTS[@]}"; do
    DIRECT_URLS+="${DIRECT_URLS:+,}http://${NODE_NAME}:${p}"
done

echo ""
echo "=============================================="
echo "ALL ${NUM_ENDPOINTS} ENDPOINT(S) READY"
echo "=============================================="
echo "  Primary endpoint: http://${NODE_NAME}:${PORT}"
echo "  Direct backends:  ${DIRECT_URLS}"
echo "  Model alias:      ${SERVED_MODEL_NAME}"
echo ""
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv || true
echo "=============================================="
echo ""

# Monitor all server PIDs (and proxy if running). If any process exits, fail
# immediately instead of burning GPU allocation in a degraded state.
while true; do
    for (( i=0; i<NUM_ENDPOINTS; i++ )); do
        if ! kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null; then
            echo "FATAL: ep${i} (pid=${SERVER_PIDS[$i]}, port=${BACKEND_PORTS[$i]}) died unexpectedly!" >&2
            echo "--- tail ${BACKEND_LOGS[$i]} ---" >&2
            tail -n 60 "${BACKEND_LOGS[$i]}" >&2 || true
            exit 1
        fi
    done
    if [[ -n "${PROXY_PID}" ]] && ! kill -0 "${PROXY_PID}" 2>/dev/null; then
        echo "FATAL: sticky proxy (pid=${PROXY_PID}) died unexpectedly!" >&2
        exit 1
    fi
    sleep 5
done
