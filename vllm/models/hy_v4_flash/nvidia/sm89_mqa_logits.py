# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM89 Triton paged FP8 MQA logits scorer for HY4.1-Flash IndexPool.

Replaces DeepGEMM's Hopper/Blackwell-only `fp8_fp4_paged_mqa_logits` on SM89
(Ada Lovelace). Uses SM89's native E4M3 FP8 tensor cores (`tl.dot` on
`float8e4nv` with FP32 accumulation) and Split-K across KV pool pages so both
single-token decode and large prefill batches saturate SM89 SMs without host
synchronization (full CUDA-graph compatibility).
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units


@triton.jit(do_not_specialize=["max_blocks", "max_model_len"])
def _sm89_fp8_paged_mqa_logits_kernel(
    q_ptr,  # float8_e4m3fn [rows, NUM_HEADS, HEAD_SIZE]
    kv_val_ptr,  # float8_e4m3fn [num_blocks, PAGE_SIZE * (HEAD_SIZE + 4)]
    kv_scale_ptr,  # float32 [num_blocks, PAGE_SIZE * (HEAD_SIZE + 4) // 4]
    weights_ptr,  # float32 [rows, NUM_HEADS]
    ctx_lens_ptr,  # int32 [rows]
    block_tables_ptr,  # int32 [rows, max_blocks]
    logits_ptr,  # float32 [rows, max_model_len]
    stride_q_row,
    stride_q_h,
    stride_w_row,
    stride_kvblk_fp8,
    stride_kvblk_f32,
    scale_region_off,  # PAGE_SIZE * HEAD_SIZE // 4
    stride_bt_row,
    stride_logits_row,
    max_blocks,
    max_model_len,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    N_SPLITS: tl.constexpr,
):
    """Score one query row against disjoint KV pool pages using FP8 tensor cores.

    Grid is `(rows, N_SPLITS)` so `grid[1]` stays small (`<= 2 * SM_COUNT`)
    while `grid[0]` scales freely to large prefill chunks.
    """
    tl.static_assert(HEAD_SIZE % 4 == 0)
    tl.static_assert(PAGE_SIZE % BLOCK_KV == 0)

    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)

    seq_len = tl.load(ctx_lens_ptr + row)
    seq_len = tl.minimum(tl.maximum(seq_len, 0), max_model_len)

    h = tl.arange(0, NUM_HEADS)
    d = tl.arange(0, HEAD_SIZE)

    # Load Q [NUM_HEADS, HEAD_SIZE] in row-major FP8; tl.trans(q) gives the
    # column-major [HEAD_SIZE, NUM_HEADS] operand required by SM89 FP8 mma.sync.
    q = tl.load(q_ptr + row * stride_q_row + h[:, None] * stride_q_h + d[None, :])
    w = tl.load(weights_ptr + row * stride_w_row + h).to(tl.float32)

    kv_col = tl.arange(0, BLOCK_KV)
    bt_row = block_tables_ptr + row * stride_bt_row
    out_row = logits_ptr + row * stride_logits_row

    for kv_start in tl.range(split * BLOCK_KV, seq_len, N_SPLITS * BLOCK_KV):
        pos = kv_start + kv_col
        logical_blk = kv_start // PAGE_SIZE
        blk_ok = logical_blk < max_blocks
        mask_pos = (pos < seq_len) & blk_ok
        page = tl.load(bt_row + logical_blk, mask=blk_ok, other=0).to(tl.int64)
        pos_in_blk = pos - logical_blk * PAGE_SIZE

        val_off = (
            page * stride_kvblk_fp8
            + pos_in_blk.to(tl.int64)[:, None] * HEAD_SIZE
            + d[None, :]
        )
        kv = tl.load(kv_val_ptr + val_off, mask=mask_pos[:, None], other=0.0)
        sc = tl.load(
            kv_scale_ptr + page * stride_kvblk_f32 + scale_region_off + pos_in_blk,
            mask=mask_pos,
            other=0.0,
        )

        # Native SM89 FP8 tensor core dot with FP32 accumulation.
        s = tl.dot(kv, tl.trans(q), out_dtype=tl.float32)
        s = tl.maximum(s, 0.0) * w[None, :]
        score = tl.sum(s, axis=1) * sc
        tl.store(
            out_row + pos,
            tl.where(blk_ok, score, float("-inf")),
            mask=pos < seq_len,
        )


def sm89_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_uint8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Compute IndexPool paged FP8 MQA logits on SM89 without DeepGEMM.

    Args:
        q_fp8: `[rows, padded_heads, 128]` or `[rows, 1, padded_heads, 128]`
            `float8_e4m3fn` queries (`padded_heads` power of 2, `>= 16`).
        kv_cache_uint8: `[num_blocks, page_size, 132]` uint8 pool pages
            (values `[page_size, 128]` FP8 followed by `[page_size]` FP32 scales).
        weights: `[rows, padded_heads]` float32 per-head weights with query
            quantization scales folded in.
        context_lens: `[rows]` or `[rows, 1]` int32 valid pool-group counts.
        block_tables: `[rows, max_blocks]` int32 per-token pool block table.
        max_model_len: Output width (multiple of `page_size`).

    Returns:
        `[rows, max_model_len]` float32 logits tensor.
    """
    if q_fp8.ndim == 4:
        assert q_fp8.shape[1] == 1
        q_fp8 = q_fp8[:, 0]
    rows, num_heads, head_size = q_fp8.shape
    assert q_fp8.dtype == torch.float8_e4m3fn
    assert head_size == 128 and q_fp8.stride(2) == 1
    assert num_heads >= 16 and (num_heads & (num_heads - 1)) == 0

    num_blocks, page_size, row_bytes = kv_cache_uint8.shape
    assert kv_cache_uint8.dtype == torch.uint8 and row_bytes == head_size + 4
    block_kv = 64
    assert page_size % block_kv == 0

    logits = torch.empty(
        (rows, max_model_len), dtype=torch.float32, device=q_fp8.device
    )
    if rows == 0:
        return logits

    kv_flat = kv_cache_uint8.reshape(num_blocks, -1)
    kv_val = kv_flat.view(torch.float8_e4m3fn)
    kv_scale = kv_flat.view(torch.float32)

    cl = context_lens.reshape(-1)
    assert cl.shape[0] == rows and block_tables.shape[0] == rows
    max_blocks = block_tables.shape[1]

    sm_count = max(1, num_compute_units())
    tiles_cap = max(1, (max_model_len + block_kv - 1) // block_kv)
    # Power-of-2 splits up to 256 keep small-batch 64K-256K decode SM-saturated
    # while bounding Triton JIT specialization count.
    raw_splits = max(1, min(256, tiles_cap, (sm_count * 4) // max(1, rows)))
    n_splits = 1 << (raw_splits.bit_length() - 1)

    _sm89_fp8_paged_mqa_logits_kernel[(rows, n_splits)](
        q_fp8,
        kv_val,
        kv_scale,
        weights,
        cl,
        block_tables,
        logits,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights.stride(0),
        kv_val.stride(0),
        kv_scale.stride(0),
        (page_size * head_size) // 4,
        block_tables.stride(0),
        logits.stride(0),
        max_blocks,
        max_model_len,
        NUM_HEADS=num_heads,
        HEAD_SIZE=head_size,
        PAGE_SIZE=page_size,
        BLOCK_KV=block_kv,
        N_SPLITS=n_splits,
        num_warps=4,
        num_stages=2,
    )
    return logits


def sm89_fp8_paged_mqa_logits_ref(
    q_fp8: torch.Tensor,
    kv_cache_uint8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Exact PyTorch reference for `sm89_fp8_paged_mqa_logits` (tests only)."""
    if q_fp8.ndim == 4:
        q_fp8 = q_fp8[:, 0]
    rows, _, head_size = q_fp8.shape
    num_blocks, page_size, _ = kv_cache_uint8.shape
    kv_flat = kv_cache_uint8.reshape(num_blocks, -1)
    kv_vals = kv_flat[:, : page_size * head_size].view(torch.float8_e4m3fn).reshape(
        num_blocks, page_size, head_size
    )
    kv_scales = kv_flat[:, page_size * head_size :].view(torch.float32).reshape(
        num_blocks, page_size
    )
    cl = context_lens.reshape(-1)
    out = torch.full(
        (rows, max_model_len), float("-inf"), dtype=torch.float32, device=q_fp8.device
    )
    for r in range(rows):
        length = min(int(cl[r].item()), max_model_len)
        if length <= 0:
            continue
        pos = torch.arange(length, device=q_fp8.device)
        pages = block_tables[r, pos // page_size].long()
        in_page = pos % page_size
        k = kv_vals[pages, in_page].float()
        sc = kv_scales[pages, in_page]
        q = q_fp8[r].float()
        scores = torch.relu(k @ q.t()) * weights[r][None, :]
        out[r, :length] = scores.sum(dim=1) * sc
    return out
