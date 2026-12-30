#!/bin/bash
#SBATCH --job-name=puli-matrix
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=00:50:00
#SBATCH --output=logs/puli_matrix_%j.log
#SBATCH --error=logs/puli_matrix_%j.log

# =============================================================================
# In-job (E endpoints x C concurrency) warm-prefix agentic sweep on 1x GH200
#
# Runs Stage 3 (KV dtype / KV unified / ubatch calibration) and Stage 4
# (multi-endpoint E=1,2,4,8 x C with MPS OFF vs ON) inside ONE single-GPU job
# so configs swap in ~10s with zero repeated SLURM queue waits.
#
# Uses llama-server --slot-save-path + /slots/{id}?action=save|restore to save
# ONE ~118K KV snapshot per KV type and restore it across all E*C slots in
# ~0.5-1s/slot (each slot holds its own physical 118K HBM KV buffer and runs
# unique per-agent +1K tool-output turns).
# =============================================================================

set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

WORKDIR="${WORKDIR:-/cluster/work/projects/nn10104k/containers}"
DEPLOY_DIR="${DEPLOY_DIR:-${WORKDIR}/deploys/add-loyal-puli}"
SB="${CONTAINER_PATH:-${WORKDIR}/llamacpp-prism-1-sandbox}"
GGUF="${MODEL_GGUF:-$(readlink -f /cluster/projects/nn10104k/huggingface/hub/models--OmarAlaaeldein--Loyal-Puli-1.5-30B-PTQ1G-GGUF/snapshots/*/*.gguf)}"
MDIR="$(dirname "${GGUF}")"
BENCH="${DEPLOY_DIR}/bench_agentic_sweep.py"

JOB_TAG="${SLURM_JOB_ID:-local_$$}"
SLOT_DIR="/tmp/puli_slots_${JOB_TAG}"
OUT_DIR="${WORKDIR}/logs/puli_matrix_${JOB_TAG}"
mkdir -p "${SLOT_DIR}" "${OUT_DIR}"

# Calibrated from Stage 2 Gate 3: 5.95 chars/tok -> --seed-tokens 118000 lands
# at ~118K real tokens, leaving headroom for 2-3 turns x (+1K delta + 512 gen)
# inside the 131,072 per-slot cap.
CPT="${CPT:-5.95}"
SEED_TOK="${SEED_TOK:-118000}"
DELTA_TOK="${DELTA_TOK:-1024}"
MAX_TOK="${MAX_TOK:-512}"
TURNS="${TURNS:-2}"
CTX_PER_SLOT="${CTX_PER_SLOT:-131072}"
TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-16}"

SERVER_PIDS=()
MPS_STARTED=0
MPS_PIPE_DIR=""
MPS_LOG_DIR=""

stop_servers() {
    local pid
    for pid in "${SERVER_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && kill "${pid}" 2>/dev/null || true
    done
    sleep 1
    for pid in "${SERVER_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && kill -9 "${pid}" 2>/dev/null || true
    done
    SERVER_PIDS=()
    if [[ "${MPS_STARTED}" == "1" && -n "${MPS_PIPE_DIR}" ]]; then
        CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}" CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIR}" \
            nvidia-cuda-mps-control <<< "quit" 2>/dev/null || true
        rm -rf "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}" 2>/dev/null || true
        MPS_STARTED=0
        MPS_PIPE_DIR=""
        MPS_LOG_DIR=""
    fi
}

cleanup() {
    stop_servers
    rm -rf "${SLOT_DIR}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_health() {
    local port="$1" pid="$2"
    local deadline=$(( $(date +%s) + 180 ))
    while (( $(date +%s) < deadline )); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            return 1
        fi
        local code
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:${port}/health" 2>/dev/null || echo "000")
        [[ "${code}" == "200" ]] && return 0
        sleep 1
    done
    return 1
}

# Run one server topology and sweep one or more concurrency levels per endpoint.
# Args: label E max_slots_per_ep levels_csv mps kv_type kv_unified ubatch think_pause_ms
run_config() {
    local label="$1" E="$2" max_c="$3" levels="$4" mps="$5" kv="$6" kvu="$7" ub="$8" pause_ms="${9:-0}"
    local total_ctx=$(( max_c * CTX_PER_SLOT ))
    local threads=$(( TOTAL_CPUS / E ))
    (( threads < 2 )) && threads=2

    echo ""
    echo "========================================================================"
    echo "[CONFIG] ${label} | E=${E} maxC=${max_c} levels=${levels} MPS=${mps} KV=${kv} KVU=${kvu} ub=${ub} pause=${pause_ms}ms"
    echo "========================================================================"

    stop_servers

    local sing_args=(--nv --bind "${MDIR}:${MDIR}:ro" --bind "${SLOT_DIR}:${SLOT_DIR}" --env "OMP_NUM_THREADS=${threads}")
    if [[ "${mps}" == "1" ]]; then
        MPS_PIPE_DIR="/tmp/mps_pipe_${JOB_TAG}_${label}"
        MPS_LOG_DIR="/tmp/mps_log_${JOB_TAG}_${label}"
        mkdir -p "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}"
        CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}" CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIR}" nvidia-cuda-mps-control -d
        MPS_STARTED=1
        sleep 1
        sing_args+=(--bind "${MPS_PIPE_DIR}:${MPS_PIPE_DIR}" --env "CUDA_MPS_PIPE_DIRECTORY=${MPS_PIPE_DIR}")
    fi

    local urls=""
    local base_port=8100
    for (( i=0; i<E; i++ )); do
        local p=$(( base_port + i ))
        local ep_log="${OUT_DIR}/${label}_ep${i}.log"
        local cmd=(
            llama-server -m "${GGUF}" --alias loyal-puli-1.5-30b
            --host 127.0.0.1 --port "${p}"
            -ngl 99 --load-mode none -fa on
            -ctk "${kv}" -ctv "${kv}"
            -np "${max_c}" -c "${total_ctx}"
            -ctxcp 32 --cache-ram 0 -sps 0.10
            --slot-save-path "${SLOT_DIR}"
            -b 4096 -ub "${ub}" -t "${threads}"
            --jinja --metrics
            --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
        )
        if [[ "${kvu}" == "1" ]]; then
            cmd+=(-kvu --kv-unified-per-slot "${CTX_PER_SLOT}")
        else
            cmd+=(-no-kvu)
        fi
        singularity exec "${sing_args[@]}" "${SB}" "${cmd[@]}" >"${ep_log}" 2>&1 &
        local pid=$!
        SERVER_PIDS+=("${pid}")
        if ! wait_health "${p}" "${pid}"; then
            echo "[FAIL] ${label} ep${i} failed to start; tail log:"
            tail -n 30 "${ep_log}" || true
            stop_servers
            return 0
        fi
        urls+="${urls:+,}http://127.0.0.1:${p}"
    done

    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | awk -v l="${label}" '{print "[VRAM] " l " idle_after_load: " $0}'

    # Per-(kv, kvu, max_c) saved 118K slot snapshot filename: llama-server
    # requires n_ctx (max_c * 131072) to match on /slots/{id}?action=restore.
    local seed_file="seed_${SEED_TOK}_${kv}_kvu${kvu}_c${max_c}.bin"
    local reuse_flag=()
    if [[ -f "${SLOT_DIR}/${seed_file}" ]]; then
        reuse_flag=(--reuse-slot-seed)
    fi

    python3 "${BENCH}" \
        --urls "${urls}" \
        --model loyal-puli-1.5-30b \
        --levels-per-ep "${levels}" \
        --seed-tokens "${SEED_TOK}" \
        --delta-tokens "${DELTA_TOK}" \
        --turns "${TURNS}" \
        --max-tokens "${MAX_TOK}" \
        --chars-per-token "${CPT}" \
        --reasoning-effort low \
        --think-pause-ms "${pause_ms}" \
        --slot-seed-file "${seed_file}" \
        ${reuse_flag[@]+"${reuse_flag[@]}"} \
        --json-out "${OUT_DIR}/${label}.json" \
        2>&1 | tee "${OUT_DIR}/${label}.csv" || echo "[WARN] bench exited non-zero for ${label}"

    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | awk -v l="${label}" '{print "[VRAM] " l " post_sweep: " $0}'
    stop_servers
}

echo "Starting puli-matrix on $(hostname) (job ${JOB_TAG})"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

# -----------------------------------------------------------------------------
# STAGE 4A: E=1 full concurrency curve at ~119K warm prefix (-no-kvu, -ub 512)
#   Stage 3 already proved -no-kvu (+61%), f16 (+19%), and -ub 512 (+8%, -3 GiB).
#   f16 fits up to C=32 (~63 GiB); q8_0 extends to C=48,64 (~67 GiB).
# -----------------------------------------------------------------------------
run_config "S4_e1_f16"             1 32 "1,2,4,8,16,24,32" 0 f16  0 512 0
run_config "S4_e1_q8_hiC"          1 64 "16,32,48,64"      0 q8_0 0 512 0

# -----------------------------------------------------------------------------
# STAGE 4B: Multi-endpoint (E=2, 4, 8) matrix at ~119K warm prefix (MPS=1)
#   Olivia GH200 GPUs run in Exclusive_Process mode -> MPS=1 is mandatory for E>1.
#   Equal total concurrency N = E*C in {4, 8, 16, 32, 48}.
# -----------------------------------------------------------------------------
# E=2 in f16 (up to C=16/ep -> N=32, ~68 GiB VRAM) and q8_0 (C=24/ep -> N=48)
run_config "S4_e2_f16_mps1"        2 16 "2,4,8,16"         1 f16  0 512 0
run_config "S4_e2_q8_mps1_hiC"     2 24 "16,24"            1 q8_0 0 512 0

# E=4 in f16 (up to C=8/ep -> N=32, ~88 GiB with -ub 512) and q8_0 (up to N=48)
run_config "S4_e4_f16_mps1"        4  8 "1,2,4,8"          1 f16  0 512 0
run_config "S4_e4_q8_mps1_hiC"     4 12 "4,8,12"           1 q8_0 0 512 0

# E=8 in q8_0 (C=1,2/ep -> N=8,16, ~75 GiB VRAM)
run_config "S4_e8_q8_mps1"         8  2 "1,2"              1 q8_0 0 512 0

# -----------------------------------------------------------------------------
# STAGE 4C: Staggered realistic agentic turn-pause check (--think-pause-ms 500)
#   Compares E=1 vs E=2 vs E=4 at N=16 under unsynchronized tool calls
#   (reuses the maxC=16/8/4 slot snapshots with zero extra cold prefill!)
# -----------------------------------------------------------------------------
run_config "S4C_e1_f16_p500"       1 32 "16"               0 f16  0 512 500
run_config "S4C_e2_f16_mps1_p500"  2 16 "8"                1 f16  0 512 500
run_config "S4C_e4_f16_mps1_p500"  4  8 "4"                1 f16  0 512 500

echo ""
echo "========================================================================"
echo "PULI MATRIX COMPLETE — results saved under ${OUT_DIR}"
echo "========================================================================"
