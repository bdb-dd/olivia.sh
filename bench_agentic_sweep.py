#!/usr/bin/env python3
"""Multi-turn warm-prefix agentic decode benchmark across E co-located endpoints.

Stdlib-only (runs on Olivia login or compute nodes with no extra deps).

Purpose:
  Find the (E endpoints on 1 GPU, C concurrent agents per endpoint) sweet spot
  for multi-turn warm-prefix agentic decode at ~131K context on llama-server
  (PrismML PTQ1_G) or any OpenAI-compatible server.

How it works for each concurrency level C (total active agents N = E * C):
  1. Each agent i in 0..N-1 is permanently pinned to `urls[i % E]` with a
     unique divergent prefix starting at token 0 (so distinct agents never
     artificially share KV cache across sessions).
  2. Turn 0 (seed / warmup, excluded from measured decode): sends a distinct
     `--seed-tokens` prompt and generates `--seed-max-tokens` (default 32) to
     establish each agent's warm KV prefix and SWA checkpoint in HBM. All N
     agents synchronize at a barrier before measured turns start.
  3. Turns 1..T (measured agentic loop): each agent appends its prior assistant
     output + a realistic `--delta-tokens` tool result (default 1024) and
     requests `--max-tokens` (default 512) with streaming SSE.
  4. Extracts actual `prompt_tokens`, `cached_tokens` (from OpenAI
     `usage.prompt_tokens_details.cached_tokens` or llama-server's
     `timings.cache_n`), TTFT, decode tok/s, and failure counts. Emits a loud
     warning if any measured turn falls below 90% prefix cache hit rate
     (catching SWA checkpoint misses or KV slot evictions immediately).

Usage:
  python3 bench_agentic_sweep.py \
      --urls http://gpu-1-10:8100,http://gpu-1-10:8101 \
      --model loyal-puli-1.5-30b \
      --levels-per-ep 1,2,4,8 \
      --seed-tokens 118000 --delta-tokens 1024 --turns 3 --max-tokens 512 \
      --reasoning-effort low
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple


PROSE_CLAUSES = [
    "The service reconciles state transitions against the write-ahead log before acknowledging each step. ",
    "When a worker detects a checksum mismatch it quarantines the segment and requests a clean replay. ",
    "Inspectors traverse the dependency graph in topological order so downstream artifacts build once. ",
    "Batch schedulers group small deltas together while bounding tail latency on long-running queries. ",
    "Checkpoints capture sliding-window boundaries so subsequent turns resume without re-reading history. ",
    "Telemetry collectors sample queue depth, memory headroom, and cache hit ratios at fixed intervals. ",
    "Each tool invocation appends structured diagnostics that the agent verifies before planning the next edit. ",
    "Graceful shutdown drains active streams and releases shared device allocations before the job exits. ",
]


def build_prose(prefix_tag: str, target_tokens: int, seed_num: int, chars_per_token: float) -> str:
    """Build low-digit prose padded to ~target_tokens, divergent from token 0."""
    if target_tokens <= 0:
        return prefix_tag
    n = len(PROSE_CLAUSES)
    parts = [f"{prefix_tag} "]
    chars = len(parts[0])
    approx_chars = int(target_tokens * chars_per_token)
    i = seed_num
    while chars < approx_chars:
        clause = PROSE_CLAUSES[(i * 7 + seed_num) % n]
        parts.append(clause)
        chars += len(clause)
        i += 1
    return ("".join(parts))[:approx_chars]


def send_chat_turn(
    url: str,
    model: str,
    messages: List[dict],
    max_tokens: int,
    session_id: str,
    reasoning_effort: str,
    temperature: float,
    top_p: float,
    timeout: float,
    id_slot: int = -1,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
    }
    if id_slot >= 0:
        body["id_slot"] = id_slot
    if reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-Session-Id": session_id,
        },
    )

    t0 = time.perf_counter()
    ttft: Optional[float] = None
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens: Optional[int] = None
    content_parts: List[str] = []

    try:
        # Disable proxy env inheritance explicitly by using an empty ProxyHandler
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue

                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok_text = delta.get("content") or ""
                    reas_text = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if ttft is None and (tok_text or reas_text):
                        ttft = time.perf_counter() - t0
                    if tok_text:
                        content_parts.append(tok_text)

                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens) or completion_tokens)
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and details.get("cached_tokens") is not None:
                        cached_tokens = int(details["cached_tokens"])

                # llama-server also emits `timings.cache_n` and `timings.prompt_n`
                timings = chunk.get("timings")
                if isinstance(timings, dict):
                    if cached_tokens is None and timings.get("cache_n") is not None:
                        cached_tokens = int(timings["cache_n"])
                    if prompt_tokens == 0 and timings.get("prompt_n") is not None:
                        prompt_tokens = int(timings.get("cache_n", 0) or 0) + int(timings.get("prompt_n", 0) or 0)
                    if completion_tokens == 0 and timings.get("predicted_n") is not None:
                        completion_tokens = int(timings["predicted_n"])

        total_s = time.perf_counter() - t0
        if ttft is None:
            ttft = total_s
        decode_s = max(total_s - ttft, 1e-6)
        reply_text = "".join(content_parts).strip()
        return {
            "ok": True,
            "ttft_s": ttft,
            "decode_s": decode_s,
            "total_s": total_s,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "reply_text": reply_text,
        }
    except Exception as exc:
        return {
            "ok": False,
            "err": f"{type(exc).__name__}: {exc}",
            "total_s": time.perf_counter() - t0,
        }


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def slot_action(url: str, slot_id: int, action: str, filename: str, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/slots/{slot_id}?action={action}",
        data=json.dumps({"filename": filename}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def prepare_shared_seed(
    url0: str,
    model: str,
    seed_tokens: int,
    seed_max_tokens: int,
    reasoning_effort: str,
    chars_per_token: float,
    temperature: float,
    top_p: float,
    timeout: float,
    slot_seed_file: str,
    reuse_existing: bool = False,
) -> Tuple[List[dict], float]:
    """Create (or reuse) a saved 118K slot KV snapshot so all E*C slots can
    restore it in <1s each instead of repeating N cold 118K prefills."""
    seed_text = build_prose(
        "Shared base repository context for warm-prefix agentic sweep.",
        seed_tokens,
        seed_num=424242,
        chars_per_token=chars_per_token,
    )
    base_messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Analyze tool outputs against the repository context concisely.",
        },
        {
            "role": "user",
            "content": seed_text + "\n\nAcknowledge the context in one short sentence.",
        },
    ]
    t0 = time.perf_counter()
    if reuse_existing:
        # Assume caller already saved slot_seed_file on disk for this KV type/ctx
        base_messages.append({"role": "assistant", "content": "Context acknowledged and ready for tool outputs."})
        return base_messages, 0.0

    r0 = send_chat_turn(
        url=url0,
        model=model,
        messages=base_messages,
        max_tokens=seed_max_tokens,
        session_id="shared-seed-slot0",
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        top_p=top_p,
        timeout=timeout,
        id_slot=0,
    )
    if not r0.get("ok"):
        raise RuntimeError(f"Shared seed Turn 0 failed: {r0.get('err')}")
    reply = r0.get("reply_text") or "Context acknowledged and ready for tool outputs."
    base_messages.append({"role": "assistant", "content": reply})
    slot_action(url0, 0, "save", slot_seed_file, timeout=timeout)
    return base_messages, time.perf_counter() - t0


def run_level(
    urls: List[str],
    model: str,
    c_per_ep: int,
    seed_tokens: int,
    delta_tokens: int,
    turns: int,
    max_tokens: int,
    seed_max_tokens: int,
    reasoning_effort: str,
    chars_per_token: float,
    think_pause_ms: int,
    seed_stagger_s: float,
    temperature: float,
    top_p: float,
    timeout: float,
    run_id: int,
    slot_seed_file: str = "",
    shared_base_messages: Optional[List[dict]] = None,
) -> dict:
    e_count = len(urls)
    total_agents = e_count * c_per_ep
    barrier = threading.Barrier(total_agents)

    seed_results: Dict[int, dict] = {}
    turn_results: Dict[int, List[dict]] = {i: [] for i in range(total_agents)}
    meas_start = [0.0]
    meas_lock = threading.Lock()

    def agent_worker(agent_idx: int) -> None:
        url = urls[agent_idx % e_count]
        slot_idx = agent_idx // e_count
        session_id = f"agent-r{run_id}-c{c_per_ep}-i{agent_idx}"

        if slot_seed_file and shared_base_messages is not None:
            # Fast, exact restore of the physical 118K KV + SWA state into this
            # agent's dedicated slot (no shared KV across agents — each slot holds
            # its own full HBM KV copy and diverges on Turn 1).
            t_r0 = time.perf_counter()
            try:
                slot_action(url, slot_idx, "restore", slot_seed_file, timeout=timeout)
                r0 = {"ok": True, "total_s": time.perf_counter() - t_r0}
            except Exception as exc:
                r0 = {"ok": False, "err": f"slot_restore: {type(exc).__name__}: {exc}", "total_s": time.perf_counter() - t_r0}
            seed_results[agent_idx] = r0
            messages = [dict(m) for m in shared_base_messages]
            pin_slot = slot_idx
        else:
            if seed_stagger_s > 0 and agent_idx > 0:
                time.sleep(seed_stagger_s * agent_idx)

            # Turn 0: unique seed prompt to populate this agent's warm KV prefix & SWA checkpoint
            seed_text = build_prose(
                f"Agent session {run_id}-{c_per_ep}-{agent_idx} repository context.",
                seed_tokens,
                seed_num=run_id * 10000 + c_per_ep * 1000 + agent_idx * 17 + 3,
                chars_per_token=chars_per_token,
            )
            messages = [
                {
                    "role": "system",
                    "content": f"You are coding agent {agent_idx} working on task batch {run_id}-{c_per_ep}. Answer concisely.",
                },
                {
                    "role": "user",
                    "content": seed_text + "\n\nAcknowledge the context in one short sentence.",
                },
            ]

            r0 = send_chat_turn(
                url=url,
                model=model,
                messages=messages,
                max_tokens=seed_max_tokens,
                session_id=session_id,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                top_p=top_p,
                timeout=timeout,
                id_slot=slot_idx,
            )
            seed_results[agent_idx] = r0
            assistant_reply = r0.get("reply_text") or "Context acknowledged and ready for the next tool output."
            messages.append({"role": "assistant", "content": assistant_reply})
            pin_slot = slot_idx

        # Synchronize all N agents so measured turns test true concurrent warm-prefix load
        try:
            barrier.wait(timeout=timeout)
        except threading.BrokenBarrierError:
            return

        if not r0.get("ok"):
            return

        with meas_lock:
            if meas_start[0] == 0.0:
                meas_start[0] = time.perf_counter()

        for t_idx in range(1, turns + 1):
            if think_pause_ms > 0:
                # Deterministic stagger across agents to mimic unsynchronized tool executions
                jitter = ((agent_idx * 37 + t_idx * 13) % 100) / 100.0
                time.sleep((think_pause_ms / 1000.0) * (0.5 + jitter))

            delta_text = build_prose(
                f"Tool output turn {t_idx} for agent {agent_idx}.",
                delta_tokens,
                seed_num=run_id * 10000 + agent_idx * 97 + t_idx * 31,
                chars_per_token=chars_per_token,
            )
            messages.append({
                "role": "user",
                "content": (
                    delta_text
                    + f"\n\nTurn {t_idx}: analyze the new tool output above, compare it with the earlier context, "
                    "and list the concrete next debugging steps in detail."
                ),
            })

            res = send_chat_turn(
                url=url,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                session_id=session_id,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                top_p=top_p,
                timeout=timeout,
                id_slot=pin_slot,
            )
            res["turn"] = t_idx
            res["agent"] = agent_idx
            res["backend"] = url
            turn_results[agent_idx].append(res)

            if not res.get("ok"):
                break
            reply = res.get("reply_text") or f"Completed analysis for turn {t_idx}."
            messages.append({"role": "assistant", "content": reply})

    t_seed_0 = time.perf_counter()
    threads = [threading.Thread(target=agent_worker, args=(i,)) for i in range(total_agents)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    t_end = time.perf_counter()

    seed_ok = [r for r in seed_results.values() if r.get("ok")]
    seed_fail = total_agents - len(seed_ok)
    seed_wall_s = (meas_start[0] - t_seed_0) if meas_start[0] > 0 else (t_end - t_seed_0)
    meas_wall_s = (t_end - meas_start[0]) if meas_start[0] > 0 else 0.0

    all_turns = [r for lst in turn_results.values() for r in lst]
    ok_turns = [r for r in all_turns if r.get("ok")]
    expected_turns = total_agents * turns
    failures = expected_turns - len(ok_turns)

    total_gen_toks = sum(r["completion_tokens"] for r in ok_turns)
    agg_tok_s = (total_gen_toks / meas_wall_s) if meas_wall_s > 0 else 0.0

    stream_tok_s = sorted(r["completion_tokens"] / r["total_s"] for r in ok_turns if r["total_s"] > 0)
    decode_only_tok_s = sorted(r["completion_tokens"] / r["decode_s"] for r in ok_turns if r["decode_s"] > 0)
    ttfts = sorted(r["ttft_s"] for r in ok_turns)
    ptoks = [r["prompt_tokens"] for r in ok_turns if r["prompt_tokens"] > 0]

    # Prefix cache hit ratio: cached_tokens / (prompt_tokens - delta_tokens) capped at 100%,
    # or raw cached_tokens / prompt_tokens if prompt_tokens is small.
    cache_hits = []
    for r in ok_turns:
        ct = r.get("cached_tokens")
        pt = r.get("prompt_tokens", 0)
        if ct is not None and pt > 0:
            cache_hits.append(100.0 * ct / pt)

    p50_stream = statistics.median(stream_tok_s) if stream_tok_s else 0.0
    p10_stream = percentile(stream_tok_s, 0.10)
    p50_decode = statistics.median(decode_only_tok_s) if decode_only_tok_s else 0.0
    p50_ttft = statistics.median(ttfts) if ttfts else 0.0
    p95_ttft = percentile(ttfts, 0.95)
    med_ptok = int(statistics.median(ptoks)) if ptoks else 0
    min_cache_hit = min(cache_hits) if cache_hits else -1.0

    print(
        f"{e_count},{c_per_ep},{total_agents},{med_ptok},{min_cache_hit:.1f},"
        f"{agg_tok_s:.1f},{p50_stream:.1f},{p10_stream:.1f},{p50_decode:.1f},"
        f"{p50_ttft:.2f},{p95_ttft:.2f},{failures},{total_gen_toks},{meas_wall_s:.1f},{seed_wall_s:.1f}",
        flush=True,
    )

    if seed_fail > 0:
        errs = [r.get("err") for r in seed_results.values() if not r.get("ok")]
        print(f"  # {seed_fail} seed failures: {errs[:3]}", flush=True)
    if failures > 0:
        errs = [r.get("err") for r in all_turns if not r.get("ok")]
        print(f"  # {failures} measured turn failures (of {expected_turns}): {errs[:3]}", flush=True)
    if cache_hits and min_cache_hit < 90.0:
        print(
            f"  # WARNING: low prefix cache hit (min={min_cache_hit:.1f}%, med={statistics.median(cache_hits):.1f}%) "
            "— check SWA checkpoints (-ctxcp), slot count (-np), and sticky routing!",
            flush=True,
        )
    elif not cache_hits and ok_turns:
        print("  # NOTE: server did not report cached_tokens / timings.cache_n in SSE chunks", flush=True)

    return {
        "E": e_count,
        "C": c_per_ep,
        "N": total_agents,
        "med_ptok": med_ptok,
        "min_cache_hit_pct": round(min_cache_hit, 2),
        "agg_tok_s": round(agg_tok_s, 2),
        "p50_stream_tok_s": round(p50_stream, 2),
        "p10_stream_tok_s": round(p10_stream, 2),
        "p50_decode_only_tok_s": round(p50_decode, 2),
        "p50_ttft_s": round(p50_ttft, 3),
        "p95_ttft_s": round(p95_ttft, 3),
        "failures": failures,
        "seed_failures": seed_fail,
        "total_gen_toks": total_gen_toks,
        "meas_wall_s": round(meas_wall_s, 2),
        "seed_wall_s": round(seed_wall_s, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-turn warm-prefix agentic sweep across E endpoints.")
    ap.add_argument("--urls", required=True, help="Comma-separated backend URLs (e.g. http://node:8100,http://node:8101)")
    ap.add_argument("--model", default="loyal-puli-1.5-30b")
    ap.add_argument("--levels-per-ep", default="1,2,4,8", help="Comma-separated concurrency levels C per endpoint")
    ap.add_argument("--seed-tokens", type=int, default=118000, help="Initial per-agent context length before measured turns")
    ap.add_argument("--delta-tokens", type=int, default=1024, help="New tool-output tokens appended on each measured turn")
    ap.add_argument("--turns", type=int, default=3, help="Number of measured warm-prefix turns per agent")
    ap.add_argument("--max-tokens", type=int, default=512, help="Completion token cap per measured turn")
    ap.add_argument("--seed-max-tokens", type=int, default=32, help="Completion token cap on Turn 0 seed")
    ap.add_argument("--reasoning-effort", default="low", help="chat_template_kwargs.reasoning_effort (empty omits)")
    ap.add_argument("--chars-per-token", type=float, default=4.5, help="Prose tokenization calibration (check med_ptok)")
    ap.add_argument("--think-pause-ms", type=int, default=0, help="Simulated tool-execution pause between turns (ms)")
    ap.add_argument("--seed-stagger-s", type=float, default=0.0, help="Optional stagger between agents during Turn 0 seed")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--slot-seed-file", default="",
                    help="Filename under server's --slot-save-path: prefill slot 0 once, save KV snapshot, "
                         "and restore into all E*C slots before measuring unique per-agent turns")
    ap.add_argument("--reuse-slot-seed", action="store_true",
                    help="Reuse an already-saved --slot-seed-file on disk instead of regenerating it on slot 0")
    ap.add_argument("--json-out", default="", help="Optional path to save structured JSON results")
    args = ap.parse_args()

    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    if not urls:
        print("Error: --urls requires at least one URL", file=sys.stderr)
        return 2

    levels = [int(x.strip()) for x in args.levels_per_ep.split(",") if x.strip()]

    shared_base_messages: Optional[List[dict]] = None
    if args.slot_seed_file:
        shared_base_messages, gen_s = prepare_shared_seed(
            url0=urls[0],
            model=args.model,
            seed_tokens=args.seed_tokens,
            seed_max_tokens=args.seed_max_tokens,
            reasoning_effort=args.reasoning_effort,
            chars_per_token=args.chars_per_token,
            temperature=args.temperature,
            top_p=args.top_p,
            timeout=args.timeout,
            slot_seed_file=args.slot_seed_file,
            reuse_existing=args.reuse_slot_seed,
        )
        print(f"# slot_seed_file={args.slot_seed_file} prepared in {gen_s:.1f}s (reuse={args.reuse_slot_seed})", flush=True)

    print(
        "E,C,N,med_ptok,min_cache_hit_pct,agg_tok_s,p50_stream_tok_s,p10_stream_tok_s,"
        "p50_decode_tok_s,p50_ttft_s,p95_ttft_s,failures,total_gen_toks,meas_wall_s,seed_wall_s",
        flush=True,
    )

    summary = []
    for idx, c_lvl in enumerate(levels, start=1):
        res = run_level(
            urls=urls,
            model=args.model,
            c_per_ep=c_lvl,
            seed_tokens=args.seed_tokens,
            delta_tokens=args.delta_tokens,
            turns=args.turns,
            max_tokens=args.max_tokens,
            seed_max_tokens=args.seed_max_tokens,
            reasoning_effort=args.reasoning_effort,
            chars_per_token=args.chars_per_token,
            think_pause_ms=args.think_pause_ms,
            seed_stagger_s=args.seed_stagger_s,
            temperature=args.temperature,
            top_p=args.top_p,
            timeout=args.timeout,
            run_id=idx,
            slot_seed_file=args.slot_seed_file,
            shared_base_messages=shared_base_messages,
        )
        summary.append(res)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"args": vars(args), "results": summary}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
