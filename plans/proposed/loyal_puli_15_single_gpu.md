# Plan: Multi-Endpoint `LoyalAI/Loyal-Puli-1.5-30B` (`PTQ1_G`) on a Single Olivia GH200 at 131K Context

**Worktree / Branch:** `add-loyal-puli` (based off `origin/add-dsv41-1214` @ `ddfb2ce`)  
**Scope:** **Track A only** — packed ternary `PTQ1_G` on `PrismML-Eng/llama.cpp` (`llama-server`), co-locating **$E$ server processes on 1× GH200 GPU** (full BF16 Muse Glimmer 1.5 on vLLM is already covered separately).  
**Target hardware:** **1× NVIDIA GH200** (`--partition=accel --gpus=1 --cpus-per-task=16 --mem=200G`, 96 GB / ~95.0 GiB HBM3, ~4.0 TB/s bandwidth, Hopper `sm_90a`, ARM64 Grace host).  
**Primary workload:** **Multi-turn warm-prefix agentic decode** at up to **131,072-token** context.  
**Goal:** Empirically find the sweet spot across **(endpoints $E$ on 1 GPU, concurrency per endpoint $C$, CUDA MPS on/off, KV dtype, micro-batch size)** for aggregate decode throughput, per-stream latency, warm-prefix TTFT, and zero-failure stability.

---

## 1. Model, Format, & Engine Ground Truth

Verified directly from `LoyalAI/Loyal-Puli-1.5-30B`, `LoyalAI/Loyal-Puli-1.5-30B-GGUF`, and `PrismML-Eng/llama.cpp#556`:

- **Architecture:** `MuseGlimmerForCausalLM` (dense 27.85B, text-only).
  - **52 layers** in a 3:1 `[sliding, sliding, sliding, full]` pattern: **39 sliding-window (`2048`)** + **13 full-attention (NoPE)** layers.
  - **16:1 GQA:** `32` query heads, `2` KV heads, `head_dim = 128`, `hidden_size = 6656`, `vocab_size = 202048`.
- **Why `PrismML-Eng/llama.cpp` (`PTQ1_G`):**
  - Official `LoyalAI` `chat.py` is a batch-1 CLI script (no server/batching); official `llama.cpp-puli-tq1g.patch` implements **CPU and Apple Metal only** (no CUDA).
  - `PrismML-Eng/llama.cpp#556` (merged 2026-12-28 @ `e636062`) adds native CUDA kernels for **`GGML_TYPE_PTQ1_G` (`146`, 1.8125 bpw)** — a bit-exact lossless repack of `Loyal-Puli-1.5-30B-TQ1_G.gguf` (**7.60 GB** on disk, **~7.24 GiB** in VRAM with all 52 layers + embeddings on GPU).
  - Verified on **H200 (Hopper SM90, CUDA 12.8)**: 44/44 `test-backend-ops` pass; **0.000250 mean KLD / 99.61% top-1** vs official CPU `TQ1_G` with `q8_0` KV (0.000273 with `f16` KV).
  - Native OpenAI API via `llama-server --jinja`: parses ATEM XML `tool_calls` and `reasoning_content` (`chat_template_kwargs: {"reasoning_effort": "low"|"medium"|"high"|"xhigh"}`; **default is `xhigh`** unless overridden).
- **License caveat (`LICENSE-NAL.txt` — No Anthropic License v1.0):**
  - Section 11 forbids integrating Puli 1.5 with Anthropic products (including Claude and **Claude Code** / `anthropic_proxy.py`). Section 10 requires attribution (`Powered by Loyal Puli 1.5 by Loyal`).

---

## 2. Memory Budget on 1× GH200 (~90 GiB Usable HBM3)

Per full **131,072-token** sequence (13 full layers × 131,072 + 39 SWA layers × 2,048; `2 × 2 × 128 = 512` elems/layer/tok):
- **`f16` KV:** **1.70 GiB / 131K slot**
- **`q8_0` KV:** **~0.90 GiB / 131K slot** (0.000250 mean KLD — virtually lossless, **recommended default**)
- **`q4_0` KV:** ~0.48 GiB (0.011 KLD — unnecessary on 96 GB GH200)

Fixed VRAM per `llama-server` process: **~8.5 GiB** (`7.24 GiB` weights/embeddings on GPU + `~0.5–1.0 GiB` compute scratch + CUDA context):

| Co-located Endpoints ($E$) | Fixed VRAM ($E \times 8.5$ GiB) | Free VRAM for KV | Max 131K Slots / Endpoint (`q8_0` / `f16`) | Total 131K Slots on 1 GPU (`q8_0` / `f16`) |
|---:|---:|---:|---:|---:|
| **1** | ~8.5 GiB | ~81.5 GiB | **~90** / ~47 | **90** / 47 |
| **2** | ~17.0 GiB | ~73.0 GiB | **~40** / ~21 | **80** / 42 |
| **4** | ~34.0 GiB | ~56.0 GiB | **~15** / ~8 | **60** / 32 |
| **6** | ~51.0 GiB | ~39.0 GiB | **~7** / ~3 | **42** / 18 |
| **8** | ~68.0 GiB | ~22.0 GiB | **~3** / ~1 | **24** / 8 |

---

## 3. Specific Design Considerations for Multi-Turn Warm-Prefix Agentic Decode + Multi-Process on 1 GPU

Because we are optimizing for **multi-turn warm-prefix agentic decode** AND running **multiple `llama-server` processes on one GH200 for the first time**, five technical details are critical:

1. **SWA Checkpoints & Unified KV Cache (Preventing Silent 120K Cache Misses):**
   - 39 of 52 layers are sliding-window (`2048`). Without SWA state checkpoints at turn boundaries, appending a new tool result forces re-prefilling the entire prefix.
   - `llama-server` handles this via **`-ctxcp 32` (`--swa-checkpoints 32`, default)** + **`--kv-unified` (`-kvu`)** + **`--kv-unified-per-slot 131072`** + **`-sps 0.10`** + `cache_prompt: true`.
   - **Must verify explicitly in Stage 2** that Turn 2 after a `+1K`-token tool-result append on a `120K` context reports **≥98% cached prompt tokens** (`timings.cache_n` / `prompt_tokens_details.cached_tokens`) and sub-second TTFT.
2. **Sticky Session Routing When $E > 1$:**
   - Naive round-robin across $E$ co-located servers would bounce Turn $k+1$ of an agent to a different process and trigger a 100K+ cold-prefill miss!
   - **In benchmarking:** pin simulated agent session `i` directly to `urls[i % E]` for its entire multi-turn trajectory.
   - **In production (if $E^* > 1$ wins):** run a lightweight intra-job sticky proxy on `:8000` (backends on `:8100..8100+E-1`) hashing a session header (`X-Session-Id`) or prefix fingerprint (first user/system message hash) to a fixed backend index, with health-checked fallback.
3. **CUDA MPS vs. Default Time-Slicing (Uncharted on Olivia):**
   - Without MPS, multiple CUDA processes on one GPU time-slice at the context-switch level — concurrent kernels from separate `llama-server` processes cannot overlap on Hopper's 132 SMs.
   - With **CUDA MPS** (`nvidia-cuda-mps-control -d`, job-scoped `CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_${SLURM_JOB_ID}`), kernels from all $E$ processes share SMs concurrently, allowing one endpoint's short delta prefill (`+512–2K` tokens) to overlap with another's `mmvq` decode.
   - **Unknown to probe first (Stage 2):** verify whether Olivia's SLURM `accel` nodes permit user-space `nvidia-cuda-mps-control` inside a 1-GPU allocation, and ensure clean shutdown (`echo quit | nvidia-cuda-mps-control`) in an `EXIT` trap so we never leave a stale MPS daemon on a shared node.
4. **Weight-Bandwidth Amplification vs. Single-Process Contention:**
   - Each separate `llama-server` reads its **own** 7.24 GiB of weights per decode step: at equal total concurrency $N = E \times C$, $E=4$ reads $4\times$ as many weight bytes per token as $E=1$.
   - Conversely, within a single `llama-server`, all $C$ slots share one C++ main loop, Jinja/tokenizer thread, KV defrag/checkpoint path, and `mmvq`→`mmq` batch transition.
   - The sweep directly measures where **single-process contention / delta-prefill interference** outweighs **weight-bandwidth multiplication**.
5. **CPU Thread Partitioning & Grace RAM Prompt Cache (`--cache-ram`):**
   - Request `--cpus-per-task=16` (or `32`) and `--mem=200G` (never `--mem=0`, so 1-GPU jobs backfill in seconds).
   - Give each endpoint `-t $((CPUS / E))` (floor 2) so $E$ processes don't oversubscribe Grace CPU cores on Jinja/tokenization/HTTP work.
   - Set `--cache-ram 0` during core HBM sweeps (isolating pure HBM capacity without host spill), then test Grace RAM prompt caching (`--cache-ram`, e.g., `64000 / E` MiB per endpoint over NVLink-C2C) in Stage 5 for oversubscribed agent pools.

---

## 4. Phased Implementation & Experiment Plan

### Stage 0 — Weight Preparation (Login Node, 0 GPU-h)
1. Download `LoyalAI/Loyal-Puli-1.5-30B-GGUF:Loyal-Puli-1.5-30B-TQ1_G.gguf` (7.60 GB) to persistent storage (`/cluster/projects/<proj>/models/loyal-puli-1.5-30b-ptq1g/`).
2. Repack bit-exact to `PTQ1_G` using `PrismML-Eng/llama.cpp/scripts/repack-tq1g-to-ptq1g.py` (or fetch `OmarAlaaeldein/Loyal-Puli-1.5-30B-PTQ1G-GGUF` and verify SHA-256 `cdea16b42a93c0ab433529766e07f3afdd9f364fcb56d6902e0497c1376f3e34`).
   - Total persistent disk used: **~7.6 GB** (delete intermediate `TQ1_G` once SHA-256 matches).

### Stage 1 — Build `PrismML-Eng/llama.cpp` Container (~0.2 GPU-h on `QOS=devel`)
Create **`build_llamacpp_gh200.sh`** (mirroring `build_vllm_gh200.sh`'s safety patterns: `--gpus=1 --cpus-per-task=16 --mem=128G --time=01:00:00`, overwrite guard, `.new.JOBID` atomic swap):
- **Base image:** `docker://nvidia/cuda:12.8.1-devel-ubuntu24.04` (verified native `arm64 linux`, 4.73 GB; exact match to PR `#556`'s H200 CUDA 12.8 validation).
- **Source:** `https://github.com/PrismML-Eng/llama.cpp.git` pinned to `prism` commit `e636062762a93e0b24affe62a8565c8a91438c0c` (or verified newer `prism` head).
- **CMake build (Hopper SM90 + quantized FlashAttention + ARMv9 Grace):**
  ```bash
  cmake -B build -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="90" \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_CPU_ARM_ARCH="armv9-a+i8mm+sve" \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build build --target llama-server llama-cli llama-bench test-backend-ops -j 16
  ```
- **Output sandbox:** `${CONTAINER_DIR}/llamacpp-prism-1-sandbox`.
- **Build-time GPU verification gate (before finalizing sandbox):**
  - `test-backend-ops -b CUDA0 -o MUL_MAT -p ptq1_g` → must pass **28/28**
  - `test-backend-ops -b CUDA0 -o GET_ROWS -p ptq1_g` → must pass **1/1**

### Stage 2 — Launcher, Correctness Gate & MPS Probe (~0.3 GPU-h on `QOS=devel`)
Create **`run_llamacpp_server.sh`** (1× GH200, `--gpus=1 --cpus-per-task=16 --mem=200G`):
- Launches `NUM_ENDPOINTS` ($E$) `llama-server` instances inside `llamacpp-prism-1-sandbox` on ports `8100 .. 8100+E-1` (or `8000` when $E=1$):
  ```bash
  llama-server -m "${MODEL_GGUF}" \
    --host 0.0.0.0 --port "${ep_port}" \
    -ngl 99 --load-mode none -fa on \
    -ctk "${KV_CACHE_TYPE}" -ctv "${KV_CACHE_TYPE}" \
    -kvu --kv-unified-per-slot "${CTX_PER_SLOT}" \
    -np "${CONCURRENCY_PER_ENDPOINT}" -c "${TOTAL_CTX}" \
    -ctxcp "${SWA_CHECKPOINTS:-32}" --cache-ram "${CACHE_RAM_MIB:-0}" \
    -b "${BATCH_SIZE:-2048}" -ub "${UBATCH_SIZE:-512}" \
    -t "${THREADS_PER_EP}" --jinja --metrics \
    --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
  ```
- `ENABLE_MPS=1` starts job-scoped `nvidia-cuda-mps-control -d` before spawning servers; `trap cleanup EXIT` kills all server PIDs and stops MPS cleanly.
- **Correctness & warm-prefix gates (all must pass before sweeping):**
  1. **Parser & tool-calling check:** verify `reasoning_content`, `content`, and `tool_calls` with `chat_template_kwargs: {"reasoning_effort": "low"}`.
  2. **Long-context needle probe (`needle_probe.py`):** passcodes at **32K, 64K, and ~125K** tokens (2% and 50% depth) with `q8_0` KV → 100% recovery.
  3. **Multi-turn warm-prefix verification at ~120K:** send Turn 1 (120K prompt), then Turn 2 (same 120K history + 1K tool-output append). Verify `timings.cache_n` / `cached_tokens` ≥ **98%** of Turn 1 tokens and TTFT drops to sub-second.
  4. **MPS smoke test on Olivia:** boot $E=2$ instances with `ENABLE_MPS=1` on 1× GH200, confirm MPS daemon starts, both ports return `/health == 200`, both serve simultaneously without CUDA errors, and `nvidia-smi` shows both processes cleanly under MPS. (If Olivia disallows MPS, document and run Stage 4 MPS-off only.)
  5. **Tokenizer calibration (`CPT`):** measure actual `prompt_tokens` vs chars on English prose so `120K` seed + 3× `+1K` tool turns + 3× `512` output stays safely under `131,072`.

### Stage 3 — Multi-Turn Agentic Benchmark Driver (`bench_agentic_sweep.py`)
Build a stdlib-only Python driver (matching `bench_sweep.py`'s zero-dep login-node style) specifically for **multi-turn warm-prefix agentic decode**:
- Accepts `--urls http://node:8100,http://node:8101,...`, `--concurrency-per-ep C` (total simulated agents $N = E \times C$), `--seed-tokens` (e.g. `32000`, `118000`), `--delta-tokens` (e.g. `1024`), `--turns 3`, `--max-tokens 512`, `--reasoning-effort low`, `--think-pause-ms` (e.g. `0` for saturated stress test, `500` for staggered agent turns).
- **Execution per agent `i` (pinned to `urls[i % E]`):**
  - **Turn 0 (discarded warmup / prefix seeding):** sends unique per-agent seed context of `seed_tokens` + `max_tokens=32` to populate HBM KV cache + SWA checkpoint. (Staggered or batched so we also record cold-seed wall time separately.)
  - **Turns 1..T (measured agentic loop):** appends assistant reply + realistic `delta_tokens` tool output, requests `max_tokens=512` (`stream=True`, `stream_options={"include_usage": True}`).
- **Metrics logged per `(E, C)` cell (CSV + JSON summary):**
  - `agg_decode_tok_s` (total completion tokens across all $N$ agents / decode wall time)
  - `p50_stream_tok_s`, `p10_stream_tok_s` (tail per-agent decode speed)
  - `p50_ttft_s`, `p95_ttft_s` (warm-prefix TTFT on `+1K` tool-result turns)
  - `min_cache_hit_pct` (from `usage.prompt_tokens_details.cached_tokens` / `timings.cache_n` — catches any slot eviction or SWA checkpoint miss!)
  - `failures`, `peak_vram_gib`, `kv_util_pct` (sampled from `/metrics` + `nvidia-smi`).

### Stage 4 — Systematic `(E, C)` Sweet-Spot Sweep (~2.0 GPU-h on `QOS=devel`)

#### Step 4A — Single-Endpoint ($E = 1$) Knob Calibration (~0.5 GPU-h)
Fix $E = 1$ at `118K` warm-prefix (`+1K` delta, `max_tokens=512`):
1. **KV dtype A/B** at $C \in \{1, 8, 16\}$: **`q8_0` vs `f16`** (confirm `q8_0` matches speed while doubling capacity).
2. **Micro-batch A/B** at $C \in \{4, 16\}$: **`-ub 512` vs `-ub 1024` vs `-ub 2048`** (optimize delta-prefill vs decode interleaving).
3. **Full $E = 1$ concurrency curve:** sweep $C \in \{1, 2, 4, 8, 16, 24, 32, 48, 64\}$ (up to HBM / latency ceiling).

#### Step 4B — Multi-Endpoint $(E \times C)$ Matrix (~1.2 GPU-h)
Using the winning `(KV, -ub)` from Step 4A, compare **equal total concurrency $N = E \times C$** at `118K` warm-prefix (plus a `32K` sanity row):

| Total Agents ($N = E \times C$) | Configurations Compared on 1× GH200 |
|---|---|
| **$N = 8$** | `(E=1, C=8)` vs `(E=2, C=4)` vs `(E=4, C=2)` vs `(E=8, C=1)` |
| **$N = 16$** | `(E=1, C=16)` vs `(E=2, C=8)` vs `(E=4, C=4)` |
| **$N = 32$** | `(E=1, C=32)` vs `(E=2, C=16)` vs `(E=4, C=8)` |
| **$N = 48$** | `(E=1, C=48)` vs `(E=2, C=24)` vs `(E=4, C=12)` |
| **$N = 64$** | `(E=1, C=64)` vs `(E=2, C=32)` |

- **MPS A/B isolation:** run the top 3 multi-endpoint cells (`2×8`, `4×4`, `2×16`) with both **`ENABLE_MPS=1`** and **`ENABLE_MPS=0`** to measure MPS's exact impact on aggregate tok/s and p95 TTFT.
- **Mixed-turn realism check:** re-run the winning 2–3 points with staggered inter-turn pauses (`--think-pause-ms 500`, mimicking external tool calls) to confirm the winner holds under realistic unsynchronized agentic traffic.

#### Step 4C — Optional Grace RAM Prompt-Cache Oversubscription (~0.3 GPU-h)
If the target workload wants *more concurrent paused agents* than HBM slots at 131K, test `--cache-ram` (spilling idle slots to 200 GB Grace LPDDR5X over NVLink-C2C) at 2× HBM slot count and measure restore TTFT.

### Stage 5 — Productionize the Winner in `olivia.sh`
Once $(E^*, C^*, \text{MPS}^*, \text{KV}^*, \text{ub}^*)$ is empirically selected:
1. If $E^* > 1$ wins: add a lightweight sticky-session intra-job HTTP router (`llamacpp_sticky_proxy.py`, stdlib/aiohttp, listening on `:8000` → `:8100..8100+E-1`, routing by `X-Session-Id` or prefix hash) so `olivia.sh tunnel` and `model_router.py` see one clean OpenAI endpoint without breaking warm prefixes.
2. Register **`loyal-puli-1.5-30b-128k-ptq1g`** (aliases: `puli`, `puli15`, `puli-1.5`, `loyal-puli`) in `presets.json` with measured perf/card fields and NAL license notice.
3. Wire `build_llamacpp_gh200.sh` / `run_llamacpp_server.sh` into `olivia.sh` (and validate with `presets.py lint` + `check_scripts.sh`).
4. Record the full $(E, C)$ matrix and winning operating point in `README.md` (`## Performance`) and `CLAUDE.md`.

---

## 5. Summary of Files to Add / Update (Once Approved)

| File | Action | Purpose |
|---|---|---|
| `build_llamacpp_gh200.sh` | New | Builds `llamacpp-prism-1-sandbox` (`nvidia/cuda:12.8.1` arm64, `PrismML-Eng/llama.cpp` @ `e636062`, SM90, `test-backend-ops` gate) |
| `run_llamacpp_server.sh` | New | 1× GH200 (`--gpus=1 --mem=200G`) launcher for $E$ co-located `llama-server` processes, optional CUDA MPS, SWA checkpoints + unified KV |
| `bench_agentic_sweep.py` | New | Multi-turn warm-prefix agentic benchmark with per-agent sticky endpoint pinning and cache-hit verification |
| `llamacpp_sticky_proxy.py` | New (if $E^* > 1$) | Intra-job prefix-sticky proxy on `:8000` fanning out to `:8100..8100+E-1` |
| `presets.json`, `olivia.sh`, `README.md`, `CLAUDE.md` | Update | Register preset, CLI dispatch, NAL license warning, and measured `(E, C)` results |

**Estimated total allocation:** **~2.5–3.0 GPU-h** on `QOS=devel` (single-GPU backfill).

---

## 6. Measured Results & Final Sweet Spot (2026-12-30, Actual Spend: ~1.6 GPU-h)

All stages (0 through 4) completed on 1× Olivia `NVIDIA GH200 120GB` (95.6 GiB HBM3, jobs `3488002`, `3488085`, `3488108`, `3488243`, `3488550`, `3488869`, `3493856`):

- **Correctness & SWA warm-prefix verified:** `test-backend-ops` 28/28 `MUL_MAT` + 1/1 `GET_ROWS`; `needle_probe.py` 3/3 passed up to **109,723 tokens**; multi-turn `+1K` deltas hit **98.7–99.0% prefix cache** with `-ctxcp 32` and **0 failures** across all tested cells (up to 64×131K).
- **Three decisive engine findings:**
  1. **`-no-kvu` + `f16` KV + `-ub 512`** delivered **+73% aggregate throughput** (`80.0 → 138.5 tok/s` at `E=1, C=8`), **3.3× lower p95 TTFT** (`23.7s → 7.1s`), and **-6.1 GiB VRAM** vs `-kvu, f16, -ub 2048`.
  2. **CUDA MPS is required for `E > 1` on Olivia** (`Exclusive_Process` compute mode rejects `MPS=0` on `ep1`); job-scoped `nvidia-cuda-mps-control` worked cleanly inside Singularity for `E = 2, 4, 6, 8`.
  3. **Hard `C = 4 → C = 5` `mmvq → mmq` cliff** (`-41%` aggregate, `-63%` decode across `E=1, 2, 4`). Keeping **`C = 4` per endpoint** and scaling `E` under MPS stays inside `mmvq`:
     - **Default balanced sweet spot (`E=2 × C=4`, `f16`, `MPS=1`):** **`202.6 tok/s`** agg, **`37.8 tok/s`** decode/stream, **`6.40 s`** p95 TTFT, `43.0 GiB` VRAM (**+56% agg / +77% decode vs `1×8`**).
     - **High-concurrency sweet spot (`E=4 × C=4`, `f16`, `MPS=1`):** **`203.1 tok/s`** agg, **`20.0 tok/s`** decode/stream, **`12.21 s`** p95 TTFT, `71.8 GiB` VRAM (**+31% agg / +39% decode vs `1×16`**).
     - **Interactive low-N (`E=1 × C=4`, `f16`):** `175.1 tok/s` agg, **`67.2 tok/s`** decode/stream, `3.80 s` p95 TTFT, `21.5 GiB` VRAM.
     - **Peak batch (`E=2 × C=16`, `f16`, `MPS=1`):** **`210.6 tok/s`** agg (`9.9 tok/s` decode, `26.8 s` p95 TTFT); **max capacity (`E=1 × C=64`, `q8_0`):** 64 concurrent 131K sessions in `68.0 GiB` VRAM.

See `README.md` (`## Performance`) for the complete `(E, C)` table. These defaults (`NUM_ENDPOINTS=2`, `CONCURRENCY_PER_ENDPOINT=4`, `KV_CACHE_TYPE=f16`, `KV_UNIFIED=0`, `UBATCH_SIZE=512`, `ENABLE_MPS=auto`) are now baked into `run_llamacpp_server.sh` and `presets.json`.

