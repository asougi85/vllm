# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4.1-Flash sparse and sliding-window MLA backend for NVIDIA SM89 (Ada).

Ada Lovelace (SM89) lacks FlashMLA and FlashInfer's SM100/SM120 sparse MLA
kernels. This backend provides a high-performance Triton Split-K sparse MLA
implementation tailored for HY4.1-Flash's geometry (latent 512 + rotary 64),
supporting:

- Both BF16 KV cache (576 BF16/row) and packed 656-byte `fp8_ds_mla` KV cache
  (512 E4M3 NoPE + 4 FP32 power-of-two tile scales + 64 BF16 RoPE).
- Per-head learnable attention sinks folded into the softmax denominator.
- Causal sliding-window layers via `FlashWindowIndexer` top-k indices.
- DFly2.1 shared-KV draft layers with non-front-packed `-1` gaps (compacted
  to a contiguous prefix in `forward_mqa` before entering the attention kernel).
- Full CUDA-graph safety (zero host syncs, static workspace reservation).
"""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    AttentionType,
    MLAAttentionImpl,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer

_LOG2E = 1.4426950408889634
_BLOCK_K = 32
_MAX_SPLITS = 16
_FP8_DS_MLA_ROW_BYTES = 656


def _select_block_h(num_heads: int) -> int:
    # Tile 32 heads per CTA when available to halve KV reads per head group
    # (critical for HY4.1-Flash's 32-head sparse and 64-head SWA layers).
    return 32 if num_heads >= 32 else 16


def use_sm89_flash_backend() -> bool:
    """Return True on SM89 GPUs or when explicitly forced for testing."""
    if os.environ.get("VLLM_HYV4_FORCE_SM89", "0") == "1":
        return True
    cap = current_platform.get_device_capability()
    return cap is not None and cap.major == 8 and cap.minor == 9


def _compute_num_splits(
    num_tokens: int,
    num_heads: int,
    topk: int,
    sm_count: int,
) -> int:
    """Static, CUDA-graph-safe Split-K heuristic targeting SM89 occupancy."""
    if num_tokens <= 0 or topk <= _BLOCK_K * 2:
        return 1
    head_groups = cdiv(num_heads, _select_block_h(num_heads))
    base_ctas = num_tokens * head_groups
    target_ctas = max(1, sm_count) * 2
    if base_ctas >= target_ctas:
        return 1
    max_useful_splits = max(1, topk // (_BLOCK_K * 2))
    ideal = triton.next_power_of_2(cdiv(target_ctas, base_ctas))
    return min(_MAX_SPLITS, ideal, triton.next_power_of_2(max_useful_splits))


@triton.jit(do_not_specialize=["num_tokens", "topk", "num_kv_rows"])
def _sparse_mla_stage1_kernel(
    q_ptr,  # [num_tokens, num_heads, 576] bf16
    kv_nope_ptr,  # bf16 [rows, 576] or fp8e4m3 [rows, 656]
    kv_scale_ptr,  # fp32 [rows, 164] (used only when IS_FP8_DS_MLA)
    kv_rope_ptr,  # bf16 [rows, 576] or bf16 [rows, 328]
    indices_ptr,  # int32 [num_tokens, topk]
    valid_counts_ptr,  # int32 [num_tokens] (used when HAS_VALID_COUNTS)
    sinks_ptr,  # fp32 [num_heads] (used when HAS_SINK and NUM_SPLITS == 1)
    out_ptr,  # bf16 [num_tokens, num_heads, 512] (NUM_SPLITS == 1)
    mid_o_ptr,  # fp32 [num_tokens, NUM_SPLITS, num_heads, 512] (NUM_SPLITS > 1)
    mid_lse_ptr,  # fp32 [num_tokens, NUM_SPLITS, num_heads] (NUM_SPLITS > 1)
    q_stride_t,
    q_stride_h,
    kv_nope_stride_r,
    kv_scale_stride_r,
    kv_rope_stride_r,
    idx_stride_t,
    out_stride_t,
    out_stride_h,
    mid_o_stride_t,
    mid_o_stride_s,
    mid_o_stride_h,
    mid_lse_stride_t,
    mid_lse_stride_s,
    scale_log2,
    num_tokens,
    topk,
    num_kv_rows,
    NUM_HEADS: tl.constexpr,
    NUM_HEAD_GROUPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_FP8_DS_MLA: tl.constexpr,
    HAS_VALID_COUNTS: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Sparse MLA attention with 4x128 NoPE + 64 RoPE tiling and online softmax.

    Grid is `(num_tokens, NUM_HEAD_GROUPS * NUM_SPLITS)` so `grid[1]` stays
    bounded (<= 256) even for very large prefill batches.
    """
    tok_id = tl.program_id(0).to(tl.int64)
    if tok_id >= num_tokens:
        return
    pid_1 = tl.program_id(1)
    head_group = pid_1 // NUM_SPLITS
    split_id = pid_1 % NUM_SPLITS

    h_offs = head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < NUM_HEADS

    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)

    q_base = q_ptr + tok_id * q_stride_t + h_offs.to(tl.int64)[:, None] * q_stride_h
    q0 = tl.load(q_base + d128[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 128 + d128[None, :], mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_base + 256 + d128[None, :], mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_base + 384 + d128[None, :], mask=h_mask[:, None], other=0.0)
    q_pe = tl.load(q_base + 512 + d64[None, :], mask=h_mask[:, None], other=0.0)

    if HAS_VALID_COUNTS:
        eff_topk = tl.minimum(tl.load(valid_counts_ptr + tok_id), topk)
    else:
        eff_topk = topk

    # Partition [0, eff_topk) across splits in BLOCK_K-aligned chunks.
    num_chunks = tl.cdiv(eff_topk, BLOCK_K)
    chunks_per_split = tl.cdiv(num_chunks, NUM_SPLITS)
    split_start = split_id * chunks_per_split * BLOCK_K
    split_end = tl.minimum(eff_topk, (split_id + 1) * chunks_per_split * BLOCK_K)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

    idx_row = indices_ptr + tok_id * idx_stride_t
    k_range = tl.arange(0, BLOCK_K)

    for k_start in range(split_start, split_end, BLOCK_K):
        k_offs = k_start + k_range
        in_range = k_offs < split_end
        kv_idx = tl.load(idx_row + k_offs, mask=in_range, other=-1)
        valid = in_range & (kv_idx >= 0) & (kv_idx < num_kv_rows)
        safe_idx = tl.where(valid, kv_idx, 0).to(tl.int64)
        valid_2d = valid[:, None]

        kv_base = kv_nope_ptr + safe_idx[:, None] * kv_nope_stride_r
        if IS_FP8_DS_MLA:
            # 656-byte row: [0..512) fp8 NoPE, [512..528) 4x fp32 scales,
            # [528..656) 64x bf16 RoPE (offset 264 in bf16 view).
            sc_base = kv_scale_ptr + safe_idx * kv_scale_stride_r + 128
            s0 = tl.load(sc_base + 0, mask=valid, other=0.0)
            s1 = tl.load(sc_base + 1, mask=valid, other=0.0)
            s2 = tl.load(sc_base + 2, mask=valid, other=0.0)
            s3 = tl.load(sc_base + 3, mask=valid, other=0.0)

            k0_fp8 = tl.load(kv_base + d128[None, :], mask=valid_2d, other=0.0)
            qk = (
                tl.dot(q0, tl.trans(k0_fp8.to(tl.bfloat16)), out_dtype=tl.float32)
                * s0[None, :]
            )
            k1_fp8 = tl.load(kv_base + 128 + d128[None, :], mask=valid_2d, other=0.0)
            qk += (
                tl.dot(q1, tl.trans(k1_fp8.to(tl.bfloat16)), out_dtype=tl.float32)
                * s1[None, :]
            )
            k2_fp8 = tl.load(kv_base + 256 + d128[None, :], mask=valid_2d, other=0.0)
            qk += (
                tl.dot(q2, tl.trans(k2_fp8.to(tl.bfloat16)), out_dtype=tl.float32)
                * s2[None, :]
            )
            k3_fp8 = tl.load(kv_base + 384 + d128[None, :], mask=valid_2d, other=0.0)
            qk += (
                tl.dot(q3, tl.trans(k3_fp8.to(tl.bfloat16)), out_dtype=tl.float32)
                * s3[None, :]
            )

            k_pe = tl.load(
                kv_rope_ptr + safe_idx[:, None] * kv_rope_stride_r + 264 + d64[None, :],
                mask=valid_2d,
                other=0.0,
            )
            qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk, out_dtype=tl.float32)
        else:
            k0 = tl.load(kv_base + d128[None, :], mask=valid_2d, other=0.0)
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            k1 = tl.load(kv_base + 128 + d128[None, :], mask=valid_2d, other=0.0)
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.float32)
            k2 = tl.load(kv_base + 256 + d128[None, :], mask=valid_2d, other=0.0)
            qk = tl.dot(q2, tl.trans(k2), acc=qk, out_dtype=tl.float32)
            k3 = tl.load(kv_base + 384 + d128[None, :], mask=valid_2d, other=0.0)
            qk = tl.dot(q3, tl.trans(k3), acc=qk, out_dtype=tl.float32)
            k_pe = tl.load(
                kv_rope_ptr + safe_idx[:, None] * kv_rope_stride_r + 512 + d64[None, :],
                mask=valid_2d,
                other=0.0,
            )
            qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk, out_dtype=tl.float32)

        qk = tl.where(valid[None, :], qk * scale_log2, float("-inf"))
        block_max = tl.max(qk, axis=1)
        has_valid = block_max > -1e30
        m_new = tl.maximum(m_i, block_max)
        m_safe = tl.where(m_new > -1e30, m_new, 0.0)
        alpha = tl.where(m_i > -1e30, tl.exp2(m_i - m_safe), 0.0)
        p = tl.where(
            valid[None, :] & has_valid[:, None],
            tl.exp2(qk - m_safe[:, None]),
            0.0,
        )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        alpha_col = alpha[:, None]
        if IS_FP8_DS_MLA:
            p0 = (p * s0[None, :]).to(tl.bfloat16)
            p1 = (p * s1[None, :]).to(tl.bfloat16)
            p2 = (p * s2[None, :]).to(tl.bfloat16)
            p3 = (p * s3[None, :]).to(tl.bfloat16)
            acc0 = tl.dot(
                p0, k0_fp8.to(tl.bfloat16), acc=acc0 * alpha_col, out_dtype=tl.float32
            )
            acc1 = tl.dot(
                p1, k1_fp8.to(tl.bfloat16), acc=acc1 * alpha_col, out_dtype=tl.float32
            )
            acc2 = tl.dot(
                p2, k2_fp8.to(tl.bfloat16), acc=acc2 * alpha_col, out_dtype=tl.float32
            )
            acc3 = tl.dot(
                p3, k3_fp8.to(tl.bfloat16), acc=acc3 * alpha_col, out_dtype=tl.float32
            )
        else:
            p_bf16 = p.to(tl.bfloat16)
            acc0 = tl.dot(p_bf16, k0, acc=acc0 * alpha_col, out_dtype=tl.float32)
            acc1 = tl.dot(p_bf16, k1, acc=acc1 * alpha_col, out_dtype=tl.float32)
            acc2 = tl.dot(p_bf16, k2, acc=acc2 * alpha_col, out_dtype=tl.float32)
            acc3 = tl.dot(p_bf16, k3, acc=acc3 * alpha_col, out_dtype=tl.float32)

    if NUM_SPLITS == 1:
        if HAS_SINK:
            sink = tl.load(sinks_ptr + h_offs, mask=h_mask, other=float("-inf")).to(
                tl.float32
            )
            sink_log2 = sink * 1.4426950408889634
            m_total = tl.maximum(m_i, sink_log2)
            m_total_safe = tl.where(m_total > -1e30, m_total, 0.0)
            scale_old = tl.where(m_i > -1e30, tl.exp2(m_i - m_total_safe), 0.0)
            sink_term = tl.where(
                sink_log2 > -1e30, tl.exp2(sink_log2 - m_total_safe), 0.0
            )
            denom = l_i * scale_old + sink_term
            inv_denom = tl.where(denom > 0.0, scale_old / denom, 0.0)
        else:
            inv_denom = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)

        inv_col = inv_denom[:, None]
        out_base = (
            out_ptr
            + tok_id * out_stride_t
            + h_offs.to(tl.int64)[:, None] * out_stride_h
        )
        tl.store(
            out_base + d128[None, :],
            (acc0 * inv_col).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            out_base + 128 + d128[None, :],
            (acc1 * inv_col).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            out_base + 256 + d128[None, :],
            (acc2 * inv_col).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
        tl.store(
            out_base + 384 + d128[None, :],
            (acc3 * inv_col).to(tl.bfloat16),
            mask=h_mask[:, None],
        )
    else:
        has_data = (m_i > -1e30) & (l_i > 0.0)
        inv_l = tl.where(has_data, 1.0 / l_i, 0.0)
        lse_log2 = tl.where(
            has_data, m_i + tl.log2(tl.maximum(l_i, 1e-30)), float("-inf")
        )
        inv_col = inv_l[:, None]
        mo_base = (
            mid_o_ptr
            + tok_id * mid_o_stride_t
            + split_id.to(tl.int64) * mid_o_stride_s
            + h_offs.to(tl.int64)[:, None] * mid_o_stride_h
        )
        tl.store(mo_base + d128[None, :], acc0 * inv_col, mask=h_mask[:, None])
        tl.store(mo_base + 128 + d128[None, :], acc1 * inv_col, mask=h_mask[:, None])
        tl.store(mo_base + 256 + d128[None, :], acc2 * inv_col, mask=h_mask[:, None])
        tl.store(mo_base + 384 + d128[None, :], acc3 * inv_col, mask=h_mask[:, None])
        tl.store(
            mid_lse_ptr
            + tok_id * mid_lse_stride_t
            + split_id.to(tl.int64) * mid_lse_stride_s
            + h_offs,
            lse_log2,
            mask=h_mask,
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _sparse_mla_merge_kernel(
    mid_o_ptr,  # fp32 [num_tokens, NUM_SPLITS, num_heads, 512]
    mid_lse_ptr,  # fp32 [num_tokens, NUM_SPLITS, num_heads]
    sinks_ptr,  # fp32 [num_heads]
    out_ptr,  # bf16 [num_tokens, num_heads, 512]
    mid_o_stride_t,
    mid_o_stride_s,
    mid_o_stride_h,
    mid_lse_stride_t,
    mid_lse_stride_s,
    out_stride_t,
    out_stride_h,
    num_tokens,
    NUM_SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Combine Split-K partial outputs and apply per-head learnable sink."""
    tok_id = tl.program_id(0).to(tl.int64)
    if tok_id >= num_tokens:
        return
    head_id = tl.program_id(1).to(tl.int64)

    lse_base = mid_lse_ptr + tok_id * mid_lse_stride_t + head_id
    m_max = float("-inf")
    if HAS_SINK:
        sink_log2 = tl.load(sinks_ptr + head_id).to(tl.float32) * 1.4426950408889634
        m_max = sink_log2
    else:
        sink_log2 = float("-inf")

    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(lse_base + s * mid_lse_stride_s)
        m_max = tl.maximum(m_max, lse_s)

    m_safe = tl.where(m_max > -1e30, m_max, 0.0)
    denom = (
        tl.where(sink_log2 > -1e30, tl.exp2(sink_log2 - m_safe), 0.0)
        if HAS_SINK
        else 0.0
    )

    d = tl.arange(0, 512)
    acc = tl.zeros((512,), dtype=tl.float32)
    mo_base = mid_o_ptr + tok_id * mid_o_stride_t + head_id * mid_o_stride_h
    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(lse_base + s * mid_lse_stride_s)
        w = tl.where(lse_s > -1e30, tl.exp2(lse_s - m_safe), 0.0)
        denom += w
        if w > 0.0:
            val = tl.load(mo_base + s * mid_o_stride_s + d)
            acc += w * val

    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    tl.store(
        out_ptr + tok_id * out_stride_t + head_id * out_stride_h + d,
        (acc * inv_denom).to(tl.bfloat16),
    )


def sm89_sparse_mla_fwd(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    topk_indices: torch.Tensor,
    scale: float,
    *,
    is_fp8_ds_mla: bool,
    valid_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    num_splits: int | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run SM89 Triton sparse MLA for BF16 or 656-byte `fp8_ds_mla` KV cache.

    Args:
        q: `[num_tokens, num_heads, 576]` BF16 absorbed queries (`512 + 64`).
        kv_rows: `[num_kv_rows, 576]` BF16 or `[num_kv_rows, 656]` uint8 flat KV.
        topk_indices: `[num_tokens, topk]` int32 physical KV row indices (`-1` pad).
        scale: Softmax scale (`1 / sqrt(qk_head_dim)`).
        is_fp8_ds_mla: Whether `kv_rows` holds packed 656B `fp8_ds_mla` rows.
        valid_counts: Optional `[num_tokens]` int32 front-compacted valid counts.
        sinks: Optional `[num_heads]` float32 per-head learnable attention sinks.
        num_splits: Optional explicit Split-K factor (power of 2).
        workspace: Optional `(mid_o, mid_lse)` workspace tensors for Split-K.

    Returns:
        `[num_tokens, num_heads, 512]` BF16 attention outputs.
    """
    num_tokens, num_heads, head_dim = q.shape
    assert head_dim == 576, f"SM89 sparse MLA expects head_dim=576, got {head_dim}"
    assert q.dtype == torch.bfloat16 and q.stride(2) == 1
    assert topk_indices.dtype == torch.int32 and topk_indices.stride(1) == 1
    topk = topk_indices.shape[1]
    out = torch.empty((num_tokens, num_heads, 512), dtype=q.dtype, device=q.device)
    if num_tokens == 0:
        return out

    num_kv_rows = kv_rows.shape[0]
    if is_fp8_ds_mla:
        assert (
            kv_rows.dtype == torch.uint8 and kv_rows.shape[1] == _FP8_DS_MLA_ROW_BYTES
        )
        assert kv_rows.stride(1) == 1 and kv_rows.stride(0) % 4 == 0
        kv_nope = kv_rows.view(torch.float8_e4m3fn)
        kv_scale = kv_rows.view(torch.float32)
        kv_rope = kv_rows.view(torch.bfloat16)
        kv_nope_stride = kv_nope.stride(0)
        kv_scale_stride = kv_scale.stride(0)
        kv_rope_stride = kv_rope.stride(0)
    else:
        assert kv_rows.dtype == torch.bfloat16 and kv_rows.shape[1] == 576
        assert kv_rows.stride(1) == 1
        kv_nope = kv_rows
        kv_scale = kv_rows
        kv_rope = kv_rows
        kv_nope_stride = kv_rows.stride(0)
        kv_scale_stride = 0
        kv_rope_stride = kv_rows.stride(0)

    if num_splits is None:
        num_splits = _compute_num_splits(
            num_tokens, num_heads, topk, num_compute_units()
        )
    else:
        num_splits = max(1, min(_MAX_SPLITS, triton.next_power_of_2(num_splits)))

    has_valid_counts = valid_counts is not None
    has_sink = sinks is not None
    if has_sink:
        assert sinks is not None
        assert sinks.dtype == torch.float32 and sinks.shape == (num_heads,)
        sinks = sinks.contiguous()

    block_h = _select_block_h(num_heads)
    head_groups = cdiv(num_heads, block_h)
    scale_log2 = float(scale) * _LOG2E

    if num_splits == 1:
        mid_o = out
        mid_lse = out
        mid_o_st = mid_o_ss = mid_o_sh = 0
        mid_lse_st = mid_lse_ss = 0
    else:
        if workspace is not None:
            mid_o_buf, mid_lse_buf = workspace
            mid_o = mid_o_buf[: num_tokens * num_splits * num_heads * 512].view(
                num_tokens, num_splits, num_heads, 512
            )
            mid_lse = mid_lse_buf[: num_tokens * num_splits * num_heads].view(
                num_tokens, num_splits, num_heads
            )
        else:
            mid_o = torch.empty(
                (num_tokens, num_splits, num_heads, 512),
                dtype=torch.float32,
                device=q.device,
            )
            mid_lse = torch.empty(
                (num_tokens, num_splits, num_heads),
                dtype=torch.float32,
                device=q.device,
            )
        mid_o_st, mid_o_ss, mid_o_sh = (
            mid_o.stride(0),
            mid_o.stride(1),
            mid_o.stride(2),
        )
        mid_lse_st, mid_lse_ss = mid_lse.stride(0), mid_lse.stride(1)

    _sparse_mla_stage1_kernel[(num_tokens, head_groups * num_splits)](
        q,
        kv_nope,
        kv_scale,
        kv_rope,
        topk_indices,
        valid_counts if has_valid_counts else topk_indices,
        sinks if has_sink else out,
        out,
        mid_o,
        mid_lse,
        q.stride(0),
        q.stride(1),
        kv_nope_stride,
        kv_scale_stride,
        kv_rope_stride,
        topk_indices.stride(0),
        out.stride(0),
        out.stride(1),
        mid_o_st,
        mid_o_ss,
        mid_o_sh,
        mid_lse_st,
        mid_lse_ss,
        scale_log2,
        num_tokens,
        topk,
        num_kv_rows,
        NUM_HEADS=num_heads,
        NUM_HEAD_GROUPS=head_groups,
        BLOCK_H=block_h,
        BLOCK_K=_BLOCK_K,
        NUM_SPLITS=num_splits,
        IS_FP8_DS_MLA=is_fp8_ds_mla,
        HAS_VALID_COUNTS=has_valid_counts,
        HAS_SINK=has_sink,
        num_warps=8 if (block_h == 32 and num_splits > 1) else 4,
        num_stages=2,
    )

    if num_splits > 1:
        _sparse_mla_merge_kernel[(num_tokens, num_heads)](
            mid_o,
            mid_lse,
            sinks if has_sink else out,
            out,
            mid_o_st,
            mid_o_ss,
            mid_o_sh,
            mid_lse_st,
            mid_lse_ss,
            out.stride(0),
            out.stride(1),
            num_tokens,
            NUM_SPLITS=num_splits,
            HAS_SINK=has_sink,
            num_warps=4,
        )

    return out


@dataclass
class FlashSM89Metadata(SparseMLACommonMetadata):
    """Attention metadata for the SM89 Triton sparse MLA backend."""


class FlashSM89MetadataBuilder(SparseMLACommonMetadataBuilder[FlashSM89Metadata]):
    """Graph-safe metadata builder for SM89 sparse and SWA MLA layers."""

    metadata_cls = FlashSM89Metadata
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update = True

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        return max_decode_query_len(vllm_config)

    def update_draft_decode_metadata(self, metadata: FlashSM89Metadata) -> None:
        num_tokens = metadata.num_decode_tokens
        if num_tokens:
            compute_token_to_req_indices(
                metadata.query_start_loc,
                metadata.req_id_per_token,
                num_tokens,
                num_tokens,
            )

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        if getattr(layer, "topk_buffer_width", None) is not None:
            self.topk_tokens = layer.topk_buffer_width
        num_q_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        threshold = {8: 128, 16: 128, 32: 128, 64: 256, 128: 1024}.get(
            num_q_heads, 1024
        )
        self._init_reorder_batch_threshold(
            threshold,
            supports_spec_as_decode=True,
            supports_dcp_with_varlen=False,
        )


class FlashSM89Impl(SparseMLACommonImpl[FlashSM89Metadata]):
    """SM89 Triton sparse MLA impl with learnable sinks and indexed SWA."""

    is_sparse = True
    supports_indexed_sliding_window = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        indexer: "Indexer | None" = None,
        **mla_args: Any,
    ) -> None:
        if any([alibi_slopes, logits_soft_cap]):
            raise NotImplementedError(
                "FlashSM89Impl does not support alibi_slopes or logits_soft_cap"
            )
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "FlashSM89Impl only supports decoder self-attention"
            )
        if kv_cache_dtype not in ("auto", "bfloat16", "fp8_ds_mla"):
            raise NotImplementedError(
                "FlashSM89Impl supports BF16 or fp8_ds_mla KV cache; "
                f"got kv_cache_dtype={kv_cache_dtype!r}."
            )
        sinks = mla_args.pop("sinks", None)
        topk_indices_buffer = mla_args.pop("topk_indices_buffer", None)
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        # Dense MHA prefill knows neither the learnable sink nor indexed SWA.
        self.supports_dense_mha_prefill = False
        self.supports_quant_query_input = False
        self.is_fp8_ds_mla = kv_cache_dtype == "fp8_ds_mla"
        if sinks is not None and (
            sinks.dtype != torch.float32 or tuple(sinks.shape) != (num_heads,)
        ):
            raise ValueError(
                f"Flash SM89 sinks must be float32 ({num_heads},), got "
                f"{sinks.dtype} {tuple(sinks.shape)}"
            )
        self.sinks: torch.Tensor | None = sinks
        self._sm_count = num_compute_units()
        assert self.topk_indices_buffer is not None

    def reserve_workspace(self) -> None:
        super().reserve_workspace()
        if not is_workspace_manager_initialized():
            return
        vllm_config = get_current_vllm_config()
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        head_groups = cdiv(self.num_heads, _select_block_h(self.num_heads))
        # Split-K bounds num_tokens * num_splits * head_groups < 4 * sm_count.
        max_tok_splits = min(
            max_tokens * _MAX_SPLITS,
            max(_MAX_SPLITS, cdiv(self._sm_count * 4, head_groups)),
        )
        current_workspace_manager().get_simultaneous(
            ((max_tok_splits * self.num_heads * 512,), torch.float32),
            ((max_tok_splits * self.num_heads,), torch.float32),
        )

    def _get_split_workspace(
        self, num_tokens: int, num_splits: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if num_splits <= 1 or not is_workspace_manager_initialized():
            return None
        mid_o_elems = num_tokens * num_splits * self.num_heads * 512
        mid_lse_elems = num_tokens * num_splits * self.num_heads
        return current_workspace_manager().get_simultaneous(
            ((mid_o_elems,), torch.float32),
            ((mid_lse_elems,), torch.float32),
        )

    def _run_mqa_kernel(
        self,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        topk_indices_physical: torch.Tensor,
        valid_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        topk = topk_indices_physical.shape[1]
        num_splits = _compute_num_splits(
            num_tokens, self.num_heads, topk, self._sm_count
        )
        workspace = self._get_split_workspace(num_tokens, num_splits)
        return sm89_sparse_mla_fwd(
            q,
            kv_rows,
            topk_indices_physical,
            self.scale,
            is_fp8_ds_mla=self.is_fp8_ds_mla,
            valid_counts=valid_counts,
            sinks=self.sinks,
            num_splits=num_splits,
            workspace=workspace,
        )

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashSM89Metadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        num_actual_toks = q.shape[0]
        assert self.topk_indices_buffer is not None
        topk_start = attn_metadata.topk_start
        topk_indices = self.topk_indices_buffer[
            topk_start : topk_start + num_actual_toks
        ]

        index_group = self.index_group
        if isinstance(index_group, HiSparseMLAIndexGroup):
            raise NotImplementedError("FlashSM89Impl does not support HiSparse")

        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        if self.is_fp8_ds_mla:
            kv_rows = kv_rows.view(torch.uint8)
        # Compact valid slots to [0, valid_counts) so DFly non-front-packed
        # rows, SWA windows, and short contexts skip all -1 padding slots.
        physical_topk, valid_counts = cast(
            tuple[torch.Tensor, torch.Tensor],
            triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[:num_actual_toks],
                attn_metadata.block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                return_valid_counts=True,
            ),
        )
        return (
            self._run_mqa_kernel(q, kv_rows, physical_topk, valid_counts=valid_counts),
            None,
        )


class FlashSM89SparseBackend(AttentionBackend):
    """SM89 Triton sparse MLA backend for HY4.1-Flash and DFly2.1."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_ds_mla",
    ]

    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA_SPARSE_SM89"

    @staticmethod
    def get_impl_cls() -> type[MLAAttentionImpl[Any]]:
        return FlashSM89Impl

    @staticmethod
    def get_builder_cls() -> type[FlashSM89MetadataBuilder]:
        return FlashSM89MetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(64)]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return align_blocks_to_rows(spec)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [576]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_hisparse(cls) -> bool:
        return False

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        if os.environ.get("VLLM_HYV4_FORCE_SM89", "0") == "1":
            return capability.major >= 8
        return capability.major == 8 and capability.minor == 9


class FlashSM89SWABackend(FlashSM89SparseBackend):
    """SM89 sliding-window MLA backend driven by `FlashWindowIndexer`."""

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True
