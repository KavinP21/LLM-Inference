#!/usr/bin/env python3
"""Benchmark & verify lossless Self-Speculative Looped Decoding (R_draft -> R_target) on CUDA.

Evaluates on real tokenized ChatML prompts (math, code, systems explanation, reasoning)
so acceptance rates reflect real text rather than synthetic repeated-token inflation.
Compares exact greedy token agreement against standard autoregressive R=8 decode and
measures effective single-stream throughput relative to the GPU's GDDR6X peak roofline.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from transformers import AutoTokenizer

try:
    from instinct import _instinct
except ImportError:
    import _instinct


PROMPTS = [
    (
        "math",
        "A store sells notebooks for $3 each and pens for $1.50 each. "
        "Maya buys 4 notebooks and some pens for a total of $21. "
        "How many pens did she buy? Show your steps clearly.",
    ),
    (
        "code",
        "Write a clean Python function `merge_intervals(intervals)` that merges all overlapping "
        "intervals and returns the sorted non-overlapping list, then explain its time complexity.",
    ),
    (
        "systems",
        "Explain the difference between a process and a thread in an operating system, "
        "including how virtual memory, context switching, and caches behave for each.",
    ),
    (
        "reasoning",
        "Explain how a hash table handles collisions, comparing separate chaining and open addressing "
        "in terms of cache locality, load factor, and deletion complexity.",
    ),
]


def _encode_chatml(tokenizer, user_text: str) -> list[int]:
    text = (
        "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return list(tokenizer.encode(text, add_special_tokens=False))


def _greedy_baseline(engine: _instinct.LoopedEngine, prompt_ids: list[int], max_new: int, eos: list[int]):
    # Warm up CUDA graphs on the first call externally; this runs one timed autoregressive decode.
    t0 = time.perf_counter()
    req_id = engine.submit(prompt_ids, max_new, eos)
    # First step runs prefill + emits token 0.
    evs = engine.step()
    t_pre = time.perf_counter()
    tokens = [evs[0].token] if evs else []
    finished = bool(evs and evs[0].finished)
    while not finished and len(tokens) < max_new:
        evs = engine.step()
        if not evs:
            break
        tokens.append(evs[0].token)
        finished = evs[0].finished
    t1 = time.perf_counter()
    engine.forget(req_id)
    decode_tokens = max(0, len(tokens) - 1)
    decode_ms = (t1 - t_pre) * 1000.0
    prefill_ms = (t_pre - t0) * 1000.0
    return tokens, decode_tokens, prefill_ms, decode_ms


def _run_suite(
    engine_path: str,
    tokenizer,
    encoded_prompts: list[tuple[str, list[int]]],
    *,
    target_depth: int,
    max_new: int,
    int8_kv: bool,
    configs: list[tuple[int, int]],
    peak_bw_gbs: float,
):
    eos = [i for i in (tokenizer.eos_token_id, 0, 2) if i is not None]
    eos = sorted(set(int(x) for x in eos))

    opts = _instinct.LoopedRuntimeOptions()
    opts.recurrence_depth = target_depth
    opts.split_adapter = True
    opts.fuse_sandwich_norm = True
    opts.share_kv_across_loops = True
    opts.use_splitk_gqa = True
    opts.int8_kv_cache = int8_kv
    opts.use_cuda_graphs = True

    max_k = max(k for _, k in configs)
    engine = _instinct.LoopedEngine(
        Path(engine_path),
        max_num_sequences=max(8, max_k + 1),
        max_model_length=2048,
        kv_cache_bytes=2048 << 20,
        options=opts,
    )
    bytes_per_tok = float(engine.estimated_decode_bytes_read(1))

    # Warmup baseline CUDA Graph (batch=1, depth=target_depth)
    _greedy_baseline(engine, encoded_prompts[0][1], 8, eos)

    base_outputs: dict[str, list[int]] = {}
    base_decode_toks = 0
    base_decode_ms = 0.0
    for name, pids in encoded_prompts:
        toks, dtoks, _, dms = _greedy_baseline(engine, pids, max_new, eos)
        base_outputs[name] = toks
        base_decode_toks += dtoks
        base_decode_ms += dms

    base_tps = base_decode_toks / (base_decode_ms / 1000.0)
    base_gbs = (bytes_per_tok * base_tps) / 1e9
    base_pct = (100.0 * base_gbs / peak_bw_gbs) if peak_bw_gbs > 0 else 0.0

    kv_label = "INT8 KV" if int8_kv else "BF16 KV"
    print(f"\n### Self-Speculative Looped Decoding ({kv_label}, target R={target_depth}, {len(encoded_prompts)} real prompts, max_new={max_new})\n")
    print(
        "| Mode | Decode tok/s | Speedup | Eff. Single-Tok BW | Accept % | Tok/Verify | Exact Greedy Match |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| Baseline R={target_depth} (CUDA Graphs) | **{base_tps:.1f}** | 1.00x | "
        f"{base_gbs:.1f} GB/s ({base_pct:.1f}%) | — | 1.00 | baseline |"
    )

    for draft_depth, k in configs:
        # Warmup draft (batch=1, R_draft) and verify (batch=K+1, R_target) CUDA Graphs.
        engine.generate_speculative(encoded_prompts[0][1], min(16, max_new), eos, draft_depth, k)

        total_decode_toks = 0
        total_decode_ms = 0.0
        total_accepted = 0
        total_drafted = 0
        total_verifies = 0
        matched_tokens = 0
        compared_tokens = 0
        exact_prompts = 0

        for name, pids in encoded_prompts:
            res = engine.generate_speculative(pids, max_new, eos, draft_depth, k)
            ref = base_outputs[name]
            total_decode_toks += max(0, len(res.tokens) - 1)
            total_decode_ms += res.decode_ms
            total_accepted += res.accepted_draft_tokens
            total_drafted += res.total_draft_tokens
            total_verifies += res.verify_steps

            n_cmp = min(len(ref), len(res.tokens))
            compared_tokens += n_cmp
            matched_tokens += sum(1 for a, b in zip(ref[:n_cmp], res.tokens[:n_cmp]) if a == b)
            if list(res.tokens) == ref:
                exact_prompts += 1

        tps = total_decode_toks / (total_decode_ms / 1000.0)
        speedup = tps / base_tps
        eff_gbs = (bytes_per_tok * tps) / 1e9
        eff_pct = (100.0 * eff_gbs / peak_bw_gbs) if peak_bw_gbs > 0 else 0.0
        accept_pct = (100.0 * total_accepted / max(1, total_drafted))
        tok_per_verify = total_decode_toks / max(1, total_verifies)
        match_pct = 100.0 * matched_tokens / max(1, compared_tokens)
        print(
            f"| Spec R={draft_depth}→{target_depth} (K={k}) | **{tps:.1f}** | **{speedup:.2f}x** | "
            f"{eff_gbs:.1f} GB/s ({eff_pct:.1f}%) | {accept_pct:.1f}% | {tok_per_verify:.2f} | "
            f"{exact_prompts}/{len(encoded_prompts)} ({match_pct:.1f}% tok) |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_path", help="Path to 850m-looped.engine")
    parser.add_argument("--tokenizer", default="kavin251/850M-Looped")
    parser.add_argument("--target-depth", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--peak-bw-gbs", type=float, default=608.1, help="GPU peak DRAM bandwidth GB/s")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    encoded = [(name, _encode_chatml(tokenizer, text)) for name, text in PROMPTS]

    configs = [(1, 4), (2, 4), (2, 6), (4, 4), (4, 6)]
    _run_suite(
        args.engine_path,
        tokenizer,
        encoded,
        target_depth=args.target_depth,
        max_new=args.max_new_tokens,
        int8_kv=False,
        configs=configs,
        peak_bw_gbs=args.peak_bw_gbs,
    )
    _run_suite(
        args.engine_path,
        tokenizer,
        encoded,
        target_depth=args.target_depth,
        max_new=args.max_new_tokens,
        int8_kv=True,
        configs=configs,
        peak_bw_gbs=args.peak_bw_gbs,
    )


if __name__ == "__main__":
    main()
