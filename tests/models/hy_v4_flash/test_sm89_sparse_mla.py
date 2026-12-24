# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM89 sparse MLA, IndexPool paged MQA logits, and W4A8 fallback tests.

Can be run both on native SM89 GPUs (4060 Ti / 4090 / L4 / L40S) and on
SM120 GPUs (RTX 5060 Ti) with `VLLM_HYV4_FORCE_SM89=1` to cross-check
numerical parity against the SM120 FlashInfer reference path.
"""

import itertools
import math

import pytest
import torch

from vllm.models.hy_v4_flash.nvidia.sm89 import (
    FlashSM89Impl,
    FlashSM89SparseBackend,
    FlashSM89SWABackend,
    sm89_sparse_mla_fwd,
)
from vllm.models.hy_v4_flash.nvidia.sm89_mqa_logits import (
    sm89_fp8_paged_mqa_logits,
    sm89_fp8_paged_mqa_logits_ref,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability


def _pack_fp8_ds_mla(kv: torch.Tensor) -> torch.Tensor:
    """Pack bf16 `[n, 576]` into 656-byte `fp8_ds_mla` rows."""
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


def _unpack_fp8_ds_mla(rows: torch.Tensor) -> torch.Tensor:
    n = rows.shape[0]
    out = torch.empty(n, 576, dtype=torch.float32, device=rows.device)
    for t in range(4):
        fp8 = rows[:, t * 128 : (t + 1) * 128].contiguous().view(torch.float8_e4m3fn)
        scale = rows[:, 512 + t * 4 : 516 + t * 4].contiguous().view(torch.float32)
        out[:, t * 128 : (t + 1) * 128] = fp8.float() * scale
    out[:, 512:] = rows[:, 528:].contiguous().view(torch.bfloat16).float()
    return out


def _sparse_mla_ref(
    q: torch.Tensor,
    kv_fp32: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact float32 sparse MLA reference with optional per-head sinks."""
    num_tokens, num_heads, _ = q.shape
    keys = kv_fp32[indices.clamp(min=0).long()]  # [T, K, 576]
    logits = torch.einsum("thd,tkd->thk", q.float(), keys) * scale
    valid = indices >= 0
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    if sinks is not None:
        sink_col = sinks.float()[None, :, None].expand(num_tokens, num_heads, 1)
        probs = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
        # Rows with zero valid keys produce all-zero attention output.
        probs = probs * valid[:, None, :].float()
    else:
        has_any = valid.any(dim=-1, keepdim=True)[:, None, :]
        safe_logits = torch.where(has_any, logits, torch.zeros_like(logits))
        probs = torch.softmax(safe_logits, dim=-1) * valid[:, None, :].float()
    values = keys[..., :512]
    return torch.einsum("thk,tkd->thd", probs, values).to(torch.bfloat16)


def test_sm89_backend_metadata_and_capabilities(monkeypatch) -> None:
    """Backend advertises SM89 capability, learnable sinks, and SWA."""
    assert FlashSM89SparseBackend.get_name() == "TRITON_MLA_SPARSE_SM89"
    assert FlashSM89SparseBackend.get_impl_cls() is FlashSM89Impl
    assert FlashSM89SparseBackend.supports_sink()
    assert FlashSM89SWABackend.supports_sink()
    assert FlashSM89SWABackend.supports_sliding_window()

    monkeypatch.delenv("VLLM_HYV4_FORCE_SM89", raising=False)
    assert FlashSM89SparseBackend.supports_compute_capability(DeviceCapability(8, 9))
    assert not FlashSM89SparseBackend.supports_compute_capability(
        DeviceCapability(9, 0)
    )

    monkeypatch.setenv("VLLM_HYV4_FORCE_SM89", "1")
    assert FlashSM89SparseBackend.supports_compute_capability(DeviceCapability(12, 0))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize(
    ("num_heads", "topk", "num_tokens", "num_splits", "is_fp8", "use_sink"),
    list(
        itertools.product(
            [8, 16, 32, 64],
            [512, 2048],
            [1, 8],
            [1, 4],
            [False, True],
            [True, False],
        )
    ),
)
def test_sm89_sparse_mla_numerical_accuracy(
    num_heads: int,
    topk: int,
    num_tokens: int,
    num_splits: int,
    is_fp8: bool,
    use_sink: bool,
) -> None:
    """Verify BF16 and fp8_ds_mla sparse MLA with sinks and Split-K."""
    torch.manual_seed(42)
    dev = torch.device("cuda")
    num_rows = 4096
    scale = 1.0 / math.sqrt(192 + 64)

    kv_bf16 = (torch.randn(num_rows, 576, device=dev) * 0.15).to(torch.bfloat16)
    if is_fp8:
        kv_rows = _pack_fp8_ds_mla(kv_bf16)
        kv_ref = _unpack_fp8_ds_mla(kv_rows)
    else:
        kv_rows = kv_bf16
        kv_ref = kv_bf16.float()

    q = (torch.randn(num_tokens, num_heads, 576, device=dev) * 0.15).to(torch.bfloat16)
    indices = torch.randint(
        0, num_rows, (num_tokens, topk), device=dev, dtype=torch.int32
    )
    # Introduce DFly-style non-front-packed -1 gaps and an empty row edge case.
    indices[:, topk // 3 : topk // 2] = -1
    indices[:, (3 * topk) // 4 :] = -1
    if num_tokens > 1:
        indices[-1, :] = -1

    sinks = (torch.randn(num_heads, device=dev) * 2.0 + 4.0) if use_sink else None

    out = sm89_sparse_mla_fwd(
        q,
        kv_rows,
        indices,
        scale,
        is_fp8_ds_mla=is_fp8,
        sinks=sinks,
        num_splits=num_splits,
    )
    ref = _sparse_mla_ref(q, kv_ref, indices, scale, sinks=sinks)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    if num_tokens > 1:
        assert torch.all(out[-1] == 0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize("num_splits", [1, 8])
def test_sm89_sparse_mla_compacted_valid_counts(num_splits: int) -> None:
    """Compacted prefix + valid_counts matches full scan with trailing -1s."""
    torch.manual_seed(7)
    dev = torch.device("cuda")
    num_tokens, num_heads, topk, num_rows = 6, 16, 2048, 2048
    scale = 1.0 / math.sqrt(256)
    kv_bf16 = (torch.randn(num_rows, 576, device=dev) * 0.1).to(torch.bfloat16)
    kv_rows = _pack_fp8_ds_mla(kv_bf16)
    kv_ref = _unpack_fp8_ds_mla(kv_rows)
    q = (torch.randn(num_tokens, num_heads, 576, device=dev) * 0.1).to(torch.bfloat16)
    sinks = torch.randn(num_heads, device=dev) * 1.5 + 3.0

    valid_counts = torch.tensor(
        [0, 1, 31, 64, 513, 1500], dtype=torch.int32, device=dev
    )
    indices = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=dev)
    for t, c in enumerate(valid_counts.tolist()):
        if c > 0:
            indices[t, :c] = torch.randint(
                0, num_rows, (c,), dtype=torch.int32, device=dev
            )

    out = sm89_sparse_mla_fwd(
        q,
        kv_rows,
        indices,
        scale,
        is_fp8_ds_mla=True,
        valid_counts=valid_counts,
        sinks=sinks,
        num_splits=num_splits,
    )
    ref = _sparse_mla_ref(q, kv_ref, indices, scale, sinks=sinks)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize(
    ("rows", "num_heads", "max_len"),
    [(1, 16, 256), (17, 16, 1024), (4, 32, 512)],
)
def test_sm89_fp8_paged_mqa_logits_matches_ref(
    rows: int, num_heads: int, max_len: int
) -> None:
    """SM89 FP8 paged MQA logits matches exact PyTorch reference."""
    cap = current_platform.get_device_capability()
    if cap is None or (cap.major, cap.minor) < (8, 9):
        pytest.skip("FP8 tensor core dot requires SM89+")

    torch.manual_seed(123)
    dev = torch.device("cuda")
    page_size = 64
    num_blocks = 32
    max_blocks = max_len // page_size

    q = (torch.randn(rows, 1, num_heads, 128, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn(rows, num_heads, device=dev, dtype=torch.float32) * 0.25

    kv_vals = (torch.randn(num_blocks, page_size, 128, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    kv_scales = torch.pow(
        2.0, torch.randint(-4, 4, (num_blocks, page_size), device=dev).float()
    )
    kv_flat = torch.empty(
        (num_blocks, page_size * 132), dtype=torch.uint8, device=dev
    )
    kv_flat[:, : page_size * 128] = kv_vals.view(torch.uint8).reshape(num_blocks, -1)
    kv_flat[:, page_size * 128 :] = kv_scales.view(torch.uint8).reshape(num_blocks, -1)
    kv_cache = kv_flat.view(num_blocks, page_size, 132)

    ctx_lens = torch.randint(1, max_len + 1, (rows, 1), dtype=torch.int32, device=dev)
    block_tables = torch.randint(
        0, num_blocks, (rows, max_blocks), dtype=torch.int32, device=dev
    )

    out = sm89_fp8_paged_mqa_logits(
        q, kv_cache, weights, ctx_lens, block_tables, max_model_len=max_len
    )
    ref = sm89_fp8_paged_mqa_logits_ref(
        q, kv_cache, weights, ctx_lens, block_tables, max_model_len=max_len
    )
    for r in range(rows):
        length = int(ctx_lens[r, 0].item())
        torch.testing.assert_close(
            out[r, :length], ref[r, :length], atol=1e-2, rtol=1e-2
        )
