#!/bin/bash
#SBATCH --job-name=build-llamacpp-gh200
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
# Bounded memory: NOT --mem=0, which reserves the whole node (~808G) and
# blocks this 1-GPU build from backfilling into a partially-used node.
#SBATCH --mem=128G
# PrismML llama.cpp compiles in ~5-10 min on 16 Grace cores — fits easily
# inside QOS=devel (02:00:00 cap, starts in seconds).
#SBATCH --time=01:00:00
#SBATCH --output=build_llamacpp_%j.log

# =============================================================================
# Build PrismML-Eng/llama.cpp (PTQ1_G CUDA ternary kernels) for NVIDIA GH200
# Target: NRIS Olivia HPC Cluster (ARM64 Grace + Hopper SM90)
# Base:   docker://nvidia/cuda:12.8.1-devel-ubuntu24.04 (native arm64)
#
# Why PrismML-Eng/llama.cpp:
#   LoyalAI/Loyal-Puli-1.5-30B-GGUF's official TQ1_G patch implements CPU and
#   Apple Metal kernels only (no CUDA). PrismML-Eng/llama.cpp#556 (merged
#   2026-12-28 at commit e636062) adds native CUDA kernels for GGML_TYPE_PTQ1_G
#   (146, 1.8125 bpw — lossless bit-exact repack of TQ1_G) plus rotated
#   Muse Glimmer 1.5 projections, verified on H200 (Hopper SM90, CUDA 12.8).
# =============================================================================

set -euo pipefail

mkdir -p "${WORKDIR:-$PWD}/logs"

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

WORKDIR="${WORKDIR:-$PWD}"
CONTAINER_DIR="${CONTAINER_DIR:-}"

if [[ -z "${CONTAINER_DIR}" ]]; then
    echo "Error: CONTAINER_DIR is not set." >&2
    echo "Set CONTAINER_DIR to the directory where containers should be created." >&2
    exit 1
fi

# Normalize preset aliases onto the shared `prism` container prefix so
# `MODEL_ID=puli`, `MODEL_ID=loyal-puli-1.5-30b-128k-ptq1g`, and `MODEL_ID=prism`
# all produce `llamacpp-prism-<index>-sandbox`.
RAW_MODEL_ID="${MODEL_ID:-prism}"
case "${RAW_MODEL_ID,,}" in
    prism|prismml|puli|puli15|puli-1.5|loyal-puli|loyal-puli-1.5-30b-128k-ptq1g)
        MODEL_ID="prism"
        ;;
    help|--help|-h|list)
        echo "Build PrismML-Eng/llama.cpp (PTQ1_G CUDA) for GH200:"
        echo "  CONTAINER_DIR=/path MODEL_ID=prism sbatch build_llamacpp_gh200.sh"
        echo "  QOS=devel ./olivia.sh build puli"
        echo ""
        echo "Key overrides:"
        echo "  LLAMACPP_REPO   Git repo (default: https://github.com/PrismML-Eng/llama.cpp.git)"
        echo "  LLAMACPP_REF    Git commit/branch/tag (default: e636062762a93e0b24affe62a8565c8a91438c0c)"
        echo "  CUDA_IMAGE      Base image (default: docker://nvidia/cuda:12.8.1-devel-ubuntu24.04)"
        echo "  CUDA_ARCH       CMake CUDA architectures (default: 90 for Hopper GH200)"
        echo "  ARM_ARCH        GGML_CPU_ARM_ARCH (default: armv9-a+i8mm+sve for Grace)"
        echo "  BUILD_INDEX     Container index (default: 1)"
        echo "  OVERWRITE       1 = atomic rebuild of existing sandbox (default: 0)"
        echo "  CREATE_SIF      1 = also convert sandbox to .sif (default: 0)"
        echo "  SKIP_GPU_TESTS  1 = skip Phase 4 test-backend-ops gate (default: 0)"
        exit 0
        ;;
    *)
        MODEL_ID="${RAW_MODEL_ID}"
        ;;
esac

BUILD_INDEX="${BUILD_INDEX:-1}"
CUDA_IMAGE="${CUDA_IMAGE:-docker://nvidia/cuda:12.8.1-devel-ubuntu24.04}"
LLAMACPP_REPO="${LLAMACPP_REPO:-https://github.com/PrismML-Eng/llama.cpp.git}"
# Pinned to PrismML-Eng/llama.cpp#556 merge commit (2026-12-28):
# "ggml, muse-glimmer : add PTQ1_G ternary type and rotated projections"
LLAMACPP_REF="${LLAMACPP_REF:-e636062762a93e0b24affe62a8565c8a91438c0c}"
CUDA_ARCH="${CUDA_ARCH:-90}"
ARM_ARCH="${ARM_ARCH:-armv9-a+i8mm+sve}"
BUILD_JOBS="${BUILD_JOBS:-${SLURM_CPUS_PER_TASK:-16}}"
OVERWRITE="${OVERWRITE:-0}"
CREATE_SIF="${CREATE_SIF:-0}"
SKIP_GPU_TESTS="${SKIP_GPU_TESTS:-0}"

SANDBOX_NAME="llamacpp-${MODEL_ID}-${BUILD_INDEX}-sandbox"
SANDBOX_PATH="${CONTAINER_DIR}/${SANDBOX_NAME}"
FINAL_SANDBOX_PATH="${SANDBOX_PATH}"
FINAL_IMAGE="${CONTAINER_DIR}/llamacpp-${MODEL_ID}-${BUILD_INDEX}.sif"

BATCH_MODE="${BATCH_MODE:-0}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    BATCH_MODE=1
fi

echo "=============================================="
echo "Building PrismML llama.cpp (PTQ1_G CUDA) for GH200"
echo "=============================================="
echo ""
echo "Build Configuration:"
echo "  Container dir:  ${CONTAINER_DIR}"
echo "  Sandbox:        ${SANDBOX_NAME}"
echo "  Sandbox path:   ${SANDBOX_PATH}"
echo "  Base image:     ${CUDA_IMAGE}"
echo "  Repo:           ${LLAMACPP_REPO}"
echo "  Ref:            ${LLAMACPP_REF}"
echo "  CUDA arch:      sm_${CUDA_ARCH}"
echo "  ARM CPU arch:   ${ARM_ARCH}"
echo "  Parallel jobs:  ${BUILD_JOBS}"
echo ""

mkdir -p "${CONTAINER_DIR}"

FAKEROOT_AVAILABLE=0
if singularity exec --fakeroot --help &>/dev/null; then
    FAKEROOT_AVAILABLE=1
    echo "Fakeroot: available"
else
    echo "Fakeroot: not available"
fi

# -----------------------------------------------------------------------------
# Phase 1: Create sandbox from CUDA 12.8 arm64 base image
# -----------------------------------------------------------------------------
echo ""
echo "[Phase 1] Creating sandbox from ${CUDA_IMAGE}..."

if [[ -d "${SANDBOX_PATH}" ]]; then
    if [[ "${BATCH_MODE}" == "1" ]]; then
        if [[ "${OVERWRITE}" == "1" ]]; then
            SWAP_TOKEN="${SLURM_JOB_ID:-$$}"
            SANDBOX_PATH="${FINAL_SANDBOX_PATH}.new.${SWAP_TOKEN}"
            echo "OVERWRITE=1: building into temporary sandbox path."
            echo "  Existing (preserved until swap): ${FINAL_SANDBOX_PATH}"
            echo "  Build target (temp):             ${SANDBOX_PATH}"
            for stale in "${FINAL_SANDBOX_PATH}".new.*; do
                if [[ -d "$stale" && "$stale" != "${SANDBOX_PATH}" ]]; then
                    echo "  Removing stale build attempt: ${stale}"
                    rm -rf "$stale"
                fi
            done
        else
            echo ""
            echo "=============================================="
            echo "ERROR: Container already exists!"
            echo "=============================================="
            echo "  Existing: ${SANDBOX_NAME}"
            echo "  Path:     ${SANDBOX_PATH}"
            echo ""
            echo "Use BUILD_INDEX=2 to build alongside it, or OVERWRITE=1 to rebuild."
            exit 1
        fi
    else
        echo "Sandbox already exists: ${SANDBOX_NAME}"
        echo "Remove it and rebuild? (y/N)"
        read -r response
        if [[ "$response" =~ ^[Yy]$ ]]; then
            rm -rf "${SANDBOX_PATH}"
        else
            echo "Using existing sandbox (will rebuild llama.cpp inside it)"
        fi
    fi
fi

if [[ ! -d "${SANDBOX_PATH}" ]]; then
    singularity build --sandbox "${SANDBOX_PATH}" "${CUDA_IMAGE}"
fi

# -----------------------------------------------------------------------------
# Phase 2: Verify CUDA toolchain & GPU visibility
# -----------------------------------------------------------------------------
echo ""
echo "[Phase 2] Verifying CUDA toolchain and GPU..."

singularity exec --nv "${SANDBOX_PATH}" bash -c '
set -euo pipefail
uname -a
nvcc --version
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
'

# -----------------------------------------------------------------------------
# Phase 3: Install build dependencies and compile PrismML llama.cpp
# -----------------------------------------------------------------------------
echo ""
echo "[Phase 3] Cloning and compiling PrismML-Eng/llama.cpp..."

SING_WRITABLE_OPTS=(--writable --nv)
if [[ "${FAKEROOT_AVAILABLE}" == "1" ]]; then
    SING_WRITABLE_OPTS=(--fakeroot "${SING_WRITABLE_OPTS[@]}")
fi

export SINGULARITYENV_LLAMACPP_REPO="${LLAMACPP_REPO}"
export SINGULARITYENV_LLAMACPP_REF="${LLAMACPP_REF}"
export SINGULARITYENV_CUDA_ARCH="${CUDA_ARCH}"
export SINGULARITYENV_ARM_ARCH="${ARM_ARCH}"
export SINGULARITYENV_BUILD_JOBS="${BUILD_JOBS}"
export APPTAINERENV_LLAMACPP_REPO="${LLAMACPP_REPO}"
export APPTAINERENV_LLAMACPP_REF="${LLAMACPP_REF}"
export APPTAINERENV_CUDA_ARCH="${CUDA_ARCH}"
export APPTAINERENV_ARM_ARCH="${ARM_ARCH}"
export APPTAINERENV_BUILD_JOBS="${BUILD_JOBS}"

singularity exec "${SING_WRITABLE_OPTS[@]}" "${SANDBOX_PATH}" bash << 'BUILDSCRIPT'
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    ninja-build \
    pkg-config \
    python3 \
    python3-minimal
rm -rf /var/lib/apt/lists/*

rm -rf /opt/llama.cpp
mkdir -p /opt/llama.cpp
cd /opt/llama.cpp

echo "Cloning ${LLAMACPP_REPO}..."
git init -q
git remote add origin "${LLAMACPP_REPO}"
# Fetch exact ref (supports full commit SHA, branch, or tag) without pulling full history.
if ! git fetch --depth 1 origin "${LLAMACPP_REF}"; then
    echo "Shallow fetch of ${LLAMACPP_REF} failed; fetching prism branch history..."
    git fetch origin prism
fi
git checkout -q FETCH_HEAD || git checkout -q "${LLAMACPP_REF}"

RESOLVED_SHA=$(git rev-parse HEAD)
echo "Checked out commit: ${RESOLVED_SHA}"

# Verify PTQ1_G support is actually present in the checked-out tree.
if ! grep -q "GGML_TYPE_PTQ1_G" ggml/include/ggml.h; then
    echo "FATAL: GGML_TYPE_PTQ1_G not found in ggml/include/ggml.h at ${RESOLVED_SHA}" >&2
    exit 1
fi
echo "Confirmed GGML_TYPE_PTQ1_G present in ggml/include/ggml.h"

# Configure with Hopper SM90, FlashAttention for all KV quants (q8_0/f16/q4_0),
# Grace ARMv9 CPU extensions, and clean RPATH into /usr/local/lib.
cmake -B build -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_CPU_ARM_ARCH="${ARM_ARCH}" \
    -DLLAMA_CURL=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DCMAKE_INSTALL_RPATH=/usr/local/lib \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON

echo "Building llama-server, llama-cli, llama-bench, llama-perplexity, test-backend-ops..."
cmake --build build \
    --target llama-server llama-cli llama-bench llama-perplexity test-backend-ops \
    -j "${BUILD_JOBS}"

# Install built binaries and shared libs directly (avoiding `cmake --install`
# failing on unbuilt test targets like test-tokenizer-0).
mkdir -p /usr/local/bin /usr/local/lib
for bin in llama-server llama-cli llama-bench llama-perplexity test-backend-ops; do
    if [[ -x "build/bin/${bin}" ]]; then
        install -m 0755 "build/bin/${bin}" "/usr/local/bin/${bin}"
    fi
done
# Copy all built shared libraries (preserving symlinks)
find build/bin -maxdepth 1 \( -name '*.so' -o -name '*.so.*' \) -exec cp -a {} /usr/local/lib/ \;
echo "/usr/local/lib" > /etc/ld.so.conf.d/llamacpp.conf
ldconfig

# Keep scripts (incl. scripts/repack-tq1g-to-ptq1g.py) and remove bulky intermediate
# object files so the sandbox stays lean on Lustre.
cat > /opt/llama.cpp/BUILD_INFO.txt << EOF
repo=${LLAMACPP_REPO}
ref=${LLAMACPP_REF}
resolved_sha=${RESOLVED_SHA}
cuda_arch=${CUDA_ARCH}
arm_arch=${ARM_ARCH}
built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

rm -rf /opt/llama.cpp/build
echo "Build and install complete."
BUILDSCRIPT

# -----------------------------------------------------------------------------
# Phase 4: Verify binaries and run PTQ1_G CUDA backend-ops gate on GH200
# -----------------------------------------------------------------------------
echo ""
echo "[Phase 4] Verifying llama-server and PTQ1_G CUDA kernels on GH200..."

singularity exec --nv "${SANDBOX_PATH}" bash -c '
set -euo pipefail
echo "=== Build Info ==="
cat /opt/llama.cpp/BUILD_INFO.txt
echo ""
echo "=== llama-server --version ==="
llama-server --version
echo ""
echo "=== Shared library check ==="
ldd /usr/local/bin/llama-server | grep -E "llama|ggml|cuda" || true
'

if [[ "${SKIP_GPU_TESTS}" == "1" ]]; then
    echo "Skipping GPU kernel tests (SKIP_GPU_TESTS=1)"
else
    echo ""
    echo "Running test-backend-ops for PTQ1_G on CUDA0 (must pass 100%)..."
    singularity exec --nv "${SANDBOX_PATH}" test-backend-ops -b CUDA0 -o MUL_MAT -p ptq1_g
    singularity exec --nv "${SANDBOX_PATH}" test-backend-ops -b CUDA0 -o GET_ROWS -p ptq1_g
    echo "✓ PTQ1_G CUDA backend ops passed on GH200!"
fi

# -----------------------------------------------------------------------------
# Atomic sandbox swap (when OVERWRITE=1 built into .new.JOBID)
# -----------------------------------------------------------------------------
if [[ "${SANDBOX_PATH}" != "${FINAL_SANDBOX_PATH}" ]]; then
    PREV_SUFFIX="prev.$(date +%Y%m%d-%H%M%S)"
    PREV_PATH="${FINAL_SANDBOX_PATH}.${PREV_SUFFIX}"
    echo ""
    echo "=============================================="
    echo "Swapping sandbox into place"
    echo "=============================================="
    echo "  Preserving old sandbox as: ${PREV_PATH}"
    mv "${FINAL_SANDBOX_PATH}" "${PREV_PATH}"
    echo "  Promoting new sandbox:     ${SANDBOX_PATH} -> ${FINAL_SANDBOX_PATH}"
    mv "${SANDBOX_PATH}" "${FINAL_SANDBOX_PATH}"
    SANDBOX_PATH="${FINAL_SANDBOX_PATH}"
    echo ""
    echo "Rollback: rm -rf '${FINAL_SANDBOX_PATH}' && mv '${PREV_PATH}' '${FINAL_SANDBOX_PATH}'"
fi

# -----------------------------------------------------------------------------
# Phase 5: Convert to SIF (optional)
# -----------------------------------------------------------------------------
echo ""
if [[ "${BATCH_MODE}" == "1" ]]; then
    if [[ "${CREATE_SIF}" == "1" ]]; then
        echo "[Phase 5] Converting sandbox to SIF (CREATE_SIF=1)..."
        singularity build "${FINAL_IMAGE}" "${SANDBOX_PATH}"
        echo "✓ Created ${FINAL_IMAGE}"
    else
        echo "[Phase 5] Skipping SIF conversion (set CREATE_SIF=1 to enable)"
    fi
else
    echo "[Phase 5] Convert sandbox to SIF image? (y/N)"
    read -r convert_response
    if [[ "$convert_response" =~ ^[Yy]$ ]]; then
        singularity build "${FINAL_IMAGE}" "${SANDBOX_PATH}"
        echo "✓ Created ${FINAL_IMAGE}"
    fi
fi

echo ""
echo "=============================================="
echo "Build Complete: ${SANDBOX_PATH}"
echo "=============================================="
echo "Next steps:"
echo "  1. Repack/stage PTQ1_G GGUF on login node (0 GPU-h)"
echo "  2. Launch server: QOS=devel ./olivia.sh server start puli"
