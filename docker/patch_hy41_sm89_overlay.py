#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply minimal, version-agnostic SM89/HY4.1-Flash patches to shared vLLM files.

Replacing entire core files like `linear/__init__.py`, `_custom_ops.py`, or
`renderers/base.py` causes ABI/API drift across base images (e.g.
`vllm/vllm-openai:hy41-flash` vs newer `nightly`). This script applies only our
surgical multi-line edits in place so the base image's surrounding APIs stay
100% intact.
"""

from __future__ import annotations

import pathlib
import re
import sys


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _write(path: pathlib.Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def patch_linear_init(vllm_dir: pathlib.Path) -> None:
    """Prioritize HummingFp8LinearKernel before MarlinFp8LinearKernel in block FP8."""
    p = vllm_dir / "model_executor/kernels/linear/__init__.py"
    src = _read(p)
    blk_match = re.search(
        r"(_POSSIBLE_FP8_BLOCK_KERNELS\b[\s\S]*?\n\})", src
    )
    if not blk_match:
        raise RuntimeError(f"_POSSIBLE_FP8_BLOCK_KERNELS not found in {p}")
    blk = blk_match.group(1)
    if re.search(
        r"HummingFp8LinearKernel,\s*\n[ \t]*MarlinFp8LinearKernel,", blk
    ):
        print(f"[skip] {p.name}: HummingFp8LinearKernel already precedes Marlin")
        return
    pattern = re.compile(
        r"(?P<indent>[ \t]*)MarlinFp8LinearKernel,\s*\n"
        r"(?P=indent)HummingFp8LinearKernel,"
    )
    new_blk, count = pattern.subn(
        r"\g<indent>HummingFp8LinearKernel,\n\g<indent>MarlinFp8LinearKernel,",
        blk,
        count=1,
    )
    if count != 1:
        raise RuntimeError(
            f"Failed to swap Humming/Marlin order in _POSSIBLE_FP8_BLOCK_KERNELS of {p}"
        )
    _write(p, src[: blk_match.start(1)] + new_blk + src[blk_match.end(1) :])
    print(f"[ok]   {p}: prioritized HummingFp8LinearKernel over Marlin")


def patch_custom_ops(vllm_dir: pathlib.Path) -> None:
    """Guard ihc_boundary_supported() to SM90+ CUDA."""
    p = vllm_dir / "_custom_ops.py"
    src = _read(p)
    fn_match = re.search(
        r"(def ihc_boundary_supported\([^\n]*\n(?:[ \t]+[^\n]*\n|\n)*)", src
    )
    if not fn_match:
        raise RuntimeError(f"ihc_boundary_supported not found in {p}")
    fn_body = fn_match.group(1)
    if "has_device_capability(90)" in fn_body:
        print(f"[skip] {p.name}: ihc_boundary_supported already has SM90 guard")
        return
    new_body, count = re.subn(
        r"([ \t]*and hidden_size <= 8192\n)",
        r"\1        and current_platform.is_cuda()\n"
        r"        and current_platform.has_device_capability(90)\n",
        fn_body,
        count=1,
    )
    if count != 1:
        raise RuntimeError(f"Failed to patch ihc_boundary_supported in {p}")
    _write(p, src[: fn_match.start(1)] + new_body + src[fn_match.end(1) :])
    print(f"[ok]   {p}: added SM90 guard to ihc_boundary_supported")


def patch_engram_config(vllm_dir: pathlib.Path) -> None:
    """Allow dp_shared_memory by default for HY4.1-Flash Engram."""
    p = vllm_dir / "config/engram.py"
    src = _read(p)
    changed = False

    old_tuple = 'for option in ("dp_shared_memory", "embedding_across_dp", "disk_offload"):'
    new_tuple = 'for option in ("embedding_across_dp", "disk_offload"):'
    if old_tuple in src:
        src = src.replace(old_tuple, new_tuple, 1)
        changed = True

    excl_pat = re.compile(
        r"\n[ \t]*and \(\s*\n"
        r"[ \t]*model_config is None\s*\n"
        r"[ \t]*or model_config\.architecture not in _FLASH_ENGRAM_ARCHITECTURES\s*\n"
        r"[ \t]*\)"
    )
    new_src, n = excl_pat.subn("", src, count=1)
    if n == 1:
        src = new_src
        changed = True

    if changed:
        _write(p, src)
        print(f"[ok]   {p}: enabled dp_shared_memory for Flash Engram")
    elif new_tuple in src:
        print(f"[skip] {p.name}: Flash Engram dp_shared_memory already enabled")
    else:
        raise RuntimeError(f"Failed to patch Flash Engram dp_shared_memory in {p}")


def patch_mla_attention(vllm_dir: pathlib.Path) -> None:
    """Canonicalize fp8/fp8_e4m3 to fp8_ds_mla for TRITON_MLA_SPARSE_SM89."""
    p = vllm_dir / "model_executor/layers/attention/mla_attention.py"
    src = _read(p)
    if "TRITON_MLA_SPARSE_SM89" in src:
        print(f"[skip] {p.name}: TRITON_MLA_SPARSE_SM89 already canonicalized")
        return
    fn_match = re.search(
        r"(def _canonicalize_sparse_mla_kv_cache_dtype\([\s\S]*?\):\n"
        r"(?:[ \t]+[^\n]*\n|\n)*?)"
        r"(    return kv_cache_dtype\n)",
        src,
    )
    if not fn_match:
        raise RuntimeError(
            f"_canonicalize_sparse_mla_kv_cache_dtype not found in {p}"
        )
    insert = (
        '    if backend_name == "TRITON_MLA_SPARSE_SM89" and kv_cache_dtype in (\n'
        '        "fp8",\n'
        '        "fp8_e4m3",\n'
        "    ):\n"
        '        return "fp8_ds_mla"\n'
    )
    new_src = src[: fn_match.start(2)] + insert + src[fn_match.start(2) :]
    _write(p, new_src)
    print(f"[ok]   {p}: added TRITON_MLA_SPARSE_SM89 fp8_ds_mla canonicalization")


def patch_reasoning_effort_enable_thinking(vllm_dir: pathlib.Path) -> None:
    """Fix enable_thinking when reasoning_effort_map maps 'none' -> 'no_think'.

    Supports both older layout (`renderers/base.py`: `resolve_chat_params`) and
    newer nightly layout (`renderers/params.py`: `RawChatParams.resolve`).
    """
    # Layout A: renderers/params.py (newer nightly)
    params_p = vllm_dir / "renderers/params.py"
    if params_p.exists():
        src = _read(params_p)
        old = 'kwargs.setdefault("enable_thinking", effort != "none")'
        if old in src:
            new = (
                'kwargs.setdefault("enable_thinking", '
                'self.reasoning_effort != "none" '
                'and effort not in ("none", "no_think", "off"))'
            )
            _write(params_p, src.replace(old, new, 1))
            print(f"[ok]   {params_p}: patched enable_thinking for no_think")
            return
        if 'effort not in ("none", "no_think", "off")' in src:
            print(f"[skip] {params_p.name}: enable_thinking already patched")
            return

    # Layout B: renderers/base.py (hy41-flash / pre-refactor)
    base_p = vllm_dir / "renderers/base.py"
    src = _read(base_p)
    if 'effort not in ("none", "no_think", "off")' in src:
        print(f"[skip] {base_p.name}: enable_thinking already patched")
        return
    old_effort = "        effort = chat_params.reasoning_effort\n"
    new_effort = (
        "        raw_effort = chat_params.reasoning_effort\n"
        "        effort = raw_effort\n"
    )
    old_kw = 'kwargs.setdefault("enable_thinking", effort != "none")'
    new_kw = (
        'kwargs.setdefault("enable_thinking", '
        'raw_effort != "none" and effort not in ("none", "no_think", "off"))'
    )
    if old_effort in src and old_kw in src:
        src = src.replace(old_effort, new_effort, 1).replace(old_kw, new_kw, 1)
        _write(base_p, src)
        print(f"[ok]   {base_p}: patched enable_thinking for no_think")
        return

    raise RuntimeError(
        "Could not locate enable_thinking effort check in renderers/params.py "
        "or renderers/base.py"
    )


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} <vllm_pkg_dir>")
    vllm_dir = pathlib.Path(sys.argv[1])
    patch_linear_init(vllm_dir)
    patch_custom_ops(vllm_dir)
    patch_engram_config(vllm_dir)
    patch_mla_attention(vllm_dir)
    patch_reasoning_effort_enable_thinking(vllm_dir)


if __name__ == "__main__":
    main()
