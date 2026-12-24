# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Microbenchmark for HY4.1-Flash SM89 Sparse MLA and IndexPool MQA Logits.

Measures steady-state latency and achieved memory bandwidth (SOL%) across
decode, DFly speculative verification, and prefill batch shapes on SM89/SM120.

Example:
    python benchmarks/kernels/benchmark_hy_v4_flash_sm89.py --kv-dtype fp8_ds_mla
"""

import argparse
import math

import torch

from vllm.models.hy_v4_flash.nvidia.sm89 import sm89_sparse_mla_fwd
from vllm.models.hy_v4_flash.nvidia.sm89_mqa_logits import sm89_fp8_paged_mqa_logits


def _pack_fp8_ds_mla(kv: torch.Tensor) -> torch.Tensor:
    n = kv.shape[0]
    rows = torch.zeros(n, 656, dtype=torch.uint8, device=kv.device)
    for t in range(4):
        tile = kv[:, t * 128 : (t + 1) * 128].float()
        amax = tile.abs().amax(-1).clamp(min=1e-4)
        scale = torch.pow(2.0, (amax / 448.0).log2().ceil())
        fp8 = (tile / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        rows[:, t * 128 : (t + 1) * 128] = fp8.view(torch.uint8)
        rows[:, 512 + t * 4 : 516 + t * 4] = scale.view(torch.uint8).view(n, 4)
    rows[:, 528:] = kv[:, 512:].contiguous().view(torch.uint8).view(n, 128)
    return rows


def _time_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def bench_sparse_mla(kv_dtype: str, num_heads: int, topk: int) -> None:
    dev = torch.device("cuda")
    is_fp8 = kv_dtype == "fp8_ds_mla"
    num_kv_rows = 32768
    kv_bf16 = (torch.randn(num_kv_rows, 576, device=dev) * 0.1).to(torch.bfloat16)
    kv_rows = _pack_fp8_ds_mla(kv_bf16) if is_fp8 else kv_bf16
    sinks = torch.randn(num_heads, device=dev, dtype=torch.float32)
    scale = 1.0 / math.sqrt(256)
    bytes_per_kv_row = 656 if is_fp8 else 1152

    print(
        f"\n=== SM89 Sparse MLA | kv={kv_dtype} | heads={num_heads} | topk={topk} ==="
    )
    print(f"{'tokens':>8} | {'time (ms)':>10} | {'eff BW (GB/s)':>14}")
    print("-" * 40)
    for num_tokens in (1, 4, 8, 16, 32, 64, 256, 1024):
        q = (torch.randn(num_tokens, num_heads, 576, device=dev) * 0.1).to(
            torch.bfloat16
        )
        indices = torch.randint(
            0, num_kv_rows, (num_tokens, topk), device=dev, dtype=torch.int32
        )
        valid_counts = torch.full(
            (num_tokens,), topk, dtype=torch.int32, device=dev
        )
        ms = _time_ms(
            lambda: sm89_sparse_mla_fwd(
                q,
                kv_rows,
                indices,
                scale,
                is_fp8_ds_mla=is_fp8,
                valid_counts=valid_counts,
                sinks=sinks,
            )
        )
        total_bytes = (
            num_tokens * topk * bytes_per_kv_row
            + num_tokens * num_heads * (576 + 512) * 2
        )
        gb_s = (total_bytes / 1e9) / (ms / 1e3)
        print(f"{num_tokens:>8} | {ms:>10.3f} | {gb_s:>14.1f}")


def bench_mqa_logits(num_heads: int, ctx_groups: int) -> None:
    dev = torch.device("cuda")
    page_size = 64
    max_len = ((ctx_groups + page_size - 1) // page_size) * page_size
    num_blocks = max(64, max_len // page_size)
    kv_cache = torch.randint(
        0, 127, (num_blocks, page_size, 132), dtype=torch.uint8, device=dev
    )
    print(
        f"\n=== SM89 IndexPool FP8 Paged MQA Logits | heads={num_heads} "
        f"| groups={ctx_groups} (ctx~{ctx_groups * 4} tok) ==="
    )
    print(f"{'tokens':>8} | {'time (ms)':>10} | {'eff BW (GB/s)':>14}")
    print("-" * 40)
    for rows in (1, 8, 16, 32, 64, 256):
        q = (torch.randn(rows, 1, num_heads, 128, device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        w = torch.randn(rows, num_heads, device=dev, dtype=torch.float32)
        cl = torch.full((rows, 1), ctx_groups, dtype=torch.int32, device=dev)
        bt = torch.randint(
            0, num_blocks, (rows, max_len // page_size), dtype=torch.int32, device=dev
        )
        ms = _time_ms(
            lambda: sm89_fp8_paged_mqa_logits(
                q, kv_cache, w, cl, bt, max_model_len=max_len
            )
        )
        total_bytes = rows * ctx_groups * (132 + 4) + rows * num_heads * 128
        gb_s = (total_bytes / 1e9) / (ms / 1e3)
        print(f"{rows:>8} | {ms:>10.3f} | {gb_s:>14.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kv-dtype", choices=("bfloat16", "fp8_ds_mla", "both"), default="both"
    )
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--ctx-groups", type=int, default=4096)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {props.name} "
        f"(SM{props.major}{props.minor}, SMs={props.multi_processor_count})"
    )

    dtypes = ("bfloat16", "fp8_ds_mla") if args.kv_dtype == "both" else (args.kv_dtype,)
    for dt in dtypes:
        bench_sparse_mla(dt, args.num_heads, args.topk)
        bench_sparse_mla(dt, args.num_heads, 512)
    bench_mqa_logits(16, args.ctx_groups)


if __name__ == "__main__":
    main()
