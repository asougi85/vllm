#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate a tiny real HY4.1-Flash checkpoint (BF16 or W4A8+FP8 INT4) for local testing.

Produces a valid safetensors checkpoint with the full HY4.1-Flash architecture
(hybrid SWA + IndexPool Sparse MLA, learnable sinks, elementwise gated MLA,
LatentMoE, iHC, Engram, and DFly2.1 with logit correction & confidence head)
shrunk to fit comfortably on a single 16 GB GPU (e.g. RTX 5060 Ti / 4060 Ti).

Usage:
    python tools/make_dummy_hy41_flash.py --output ./dummy-hy41-flash-int4 --mode int4
    VLLM_HYV4_FORCE_SM89=1 vllm serve ./dummy-hy41-flash-int4 \
        --dtype bfloat16 --speculative-config '{"num_speculative_tokens":5,"method":"dfly"}'
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def _pack_sym_int4_uint4b8(
    weight_bf16: torch.Tensor, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 weight to compressed-tensors symmetric INT4 (uint4b8)."""
    n, k = weight_bf16.shape
    assert k % group_size == 0 and k % 8 == 0
    w = weight_bf16.float().view(n, k // group_size, group_size)
    scales = (w.abs().amax(dim=-1).clamp(min=1e-5) / 7.0).to(torch.bfloat16)
    q = torch.round(w / scales.float().unsqueeze(-1)).clamp(-8, 7).to(torch.int32)
    u4 = (q + 8).view(n, k // 8, 8)
    packed = torch.zeros((n, k // 8), dtype=torch.int32)
    for i in range(8):
        packed |= (u4[:, :, i] & 0xF) << (4 * i)
    shape = torch.tensor([n, k], dtype=torch.int64)
    return packed, scales, shape


def _quant_fp8_block128(
    weight_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 weight to 128x128 block FP8 E4M3 (pad-safe)."""
    n, k = weight_bf16.shape
    nb, kb = (n + 127) // 128, (k + 127) // 128
    padded = torch.zeros((nb * 128, kb * 128), dtype=torch.float32)
    padded[:n, :k] = weight_bf16.float()
    blocks = padded.view(nb, 128, kb, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-4)
    scale = (amax / 448.0).to(torch.float32)
    q = (
        (blocks / scale[:, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(nb * 128, kb * 128)[:n, :k]
        .contiguous()
    )
    return q, scale


def _rand_bf16(*shape: int, std: float = 0.02) -> torch.Tensor:
    return (torch.randn(*shape) * std).to(torch.bfloat16)


def _add_linear(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    out_dim: int,
    in_dim: int,
    quant: str,
) -> None:
    w = _rand_bf16(out_dim, in_dim)
    if quant == "fp8":
        q, s = _quant_fp8_block128(w)
        tensors[f"{prefix}.weight"] = q
        tensors[f"{prefix}.weight_scale"] = s
    elif quant == "w4a8":
        p, s, sh = _pack_sym_int4_uint4b8(w, group_size=128)
        tensors[f"{prefix}.weight_packed"] = p
        tensors[f"{prefix}.weight_scale"] = s
        tensors[f"{prefix}.weight_shape"] = sh
    else:
        tensors[f"{prefix}.weight"] = w


def _build_quantization_config() -> dict:
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "global_compression_ratio": None,
        "kv_cache_scheme": None,
        "transform_config": {},
        "ignore": [
            "lm_head",
            "model.embed_tokens",
            "re:.*\\.gate$",
            "re:.*\\.engram_layer\\..*",
            "re:.*\\.indexer\\..*",
            "re:.*\\.hc_.*",
            "re:.*\\.confidence_head\\..*",
            "re:.*\\.routed_expert_.*_proj$",
        ],
        "config_groups": {
            "group_fp8_attn": {
                "format": "float-quantized",
                "targets": [
                    "re:model\\.layers\\.\\d+\\.self_attn\\.(q_a_proj|kv_a_proj_with_mqa|q_b_proj|kv_b_proj|linear_gate|o_proj)$",
                    "re:model\\.layers\\.\\d+\\.mlp\\.(gate_proj|up_proj|down_proj|shared_experts\\.(gate_proj|up_proj|down_proj))$",
                    "re:model\\.dfly_layers\\.\\d+\\.(self_attn\\.(q_a_proj|kv_a_proj_with_mqa|q_b_proj|kv_b_proj|linear_gate|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))$",
                    "re:model\\.dfly_layers\\.mtp_fusion\\.eh_proj$",
                ],
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "block",
                    "block_structure": [128, 128],
                    "symmetric": True,
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 128,
                    "symmetric": True,
                    "dynamic": True,
                },
            },
            "group_w4a8_experts": {
                "format": "pack-quantized",
                "targets": [
                    "re:model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$",
                    "re:model\\.dfly_layers\\.logit_correction\\.(gate_up_proj|gate_proj|up_proj|down_proj|out_proj)$",
                ],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "strategy": "group",
                    "group_size": 128,
                    "symmetric": True,
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "token",
                    "symmetric": True,
                    "dynamic": True,
                },
            },
        },
    }


def build_dummy_checkpoint(output_dir: Path, mode: str, seed: int) -> None:
    torch.manual_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dimensions divisible by 128/256 for FP8 block-128, INT4 group-128, TP<=8.
    vocab_size = 4096
    hidden_size = 1024
    dense_inter = 1024
    moe_inter = 512
    routed_latent = 512
    num_experts = 16
    num_experts_per_tok = 4
    num_heads = 16
    swa_heads = 16
    q_lora_rank = 512
    kv_lora_rank = 512
    qk_nope_head_dim = 192
    qk_rope_head_dim = 64
    v_head_dim = 256
    hc_mult = 4
    num_layers = 4
    # Layer 0: dense+SWA, Layer 1: MoE+SWA, Layer 2: MoE+Sparse, Layer 3: MoE+Sparse
    # Keeping both sparse layers on the second half lets even PP=2 run DFly2.1 directly.
    layer_types = [
        "sliding_attention",
        "sliding_attention",
        "indexed_attention",
        "indexed_attention",
    ]
    mlp_layer_types = ["dense", "sparse", "sparse", "sparse"]
    # DFly2.1: 2 draft layers reusing sparse layers 2 and 3 (both on last stage for PP=2)
    dfly_layers = 2
    dfly_target_kv = [2, 3]
    dfly_target_index = [2, 3]
    dfly_inter = 1024
    lc_rank = 256
    lc_inter = 512
    dfly_block_size = 6

    engram_layer_ids = [2]  # 1-based layer id -> layer index 1
    engram_n_heads = 8
    engram_embed_per_ngram = 128
    engram_head_dim = engram_embed_per_ngram // engram_n_heads
    engram_vocab_sizes = {
        "2": [
            [101, 103, 107, 109, 113, 127, 131, 137],
            [139, 149, 151, 157, 163, 167, 173, 179],
        ]
    }

    is_int4 = mode == "int4"
    attn_q = "fp8" if is_int4 else "bf16"
    dense_q = "fp8" if is_int4 else "bf16"
    expert_q = "w4a8" if is_int4 else "bf16"
    lc_q = "w4a8" if is_int4 else "bf16"

    config = {
        "architectures": ["HYV4FlashForCausalLM"],
        "model_type": "hy_v4_flash",
        "torch_dtype": "bfloat16",
        "vocab_size": vocab_size,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "hidden_size": hidden_size,
        "intermediate_size": dense_inter,
        "moe_intermediate_size": moe_inter,
        "routed_expert_hidden_size": routed_latent,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "swa_num_attention_heads": swa_heads,
        "q_lora_rank": q_lora_rank,
        "kv_lora_rank": kv_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
        "swa_qk_nope_head_dim": qk_nope_head_dim,
        "swa_qk_rope_head_dim": qk_rope_head_dim,
        "swa_v_head_dim": v_head_dim,
        "n_routed_experts": num_experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": num_experts_per_tok,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 16384,
        "layer_types": layer_types,
        "mlp_layer_types": mlp_layer_types,
        "indexer_types": ["full"] * num_layers,
        "sliding_window": 512,
        "use_compressed_indexer": True,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_num_attention_heads": 16,
        "compressed_indexer_head_dim": 128,
        "compressed_indexer_group_topk": 512,
        "compressed_indexer_candidate_topk": 2048,
        "compressed_indexer_skip_fine_select": True,
        "compressed_indexer_reuse_fine_indexer": False,
        "compressed_indexer_key_pooling": "gated",
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_n_heads": 16,
        "gated_mla": True,
        "gating_type": "elementwise",
        "learnable_sink": True,
        "sandwich_norm": True,
        "dsa_skip_attn_post_norm": False,
        "qk_norm": True,
        "enable_ihc": True,
        "hc_mult": hc_mult,
        "rope_parameters": {
            "indexed_attention": {"rope_type": "default", "rope_theta": 1000000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "mrope_section": [12, 10, 10],
            "mrope_interleaved": True,
        },
        "engram_layer_ids": engram_layer_ids,
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": engram_embed_per_ngram,
        "engram_n_head_per_ngram": engram_n_heads,
        "engram_pad_id": 0,
        "engram_seed": 42,
        "engram_fp8_embedding": False,
        "engram_layer_head_vocab_sizes": engram_vocab_sizes,
        # DFly2.1 fields
        "dfly_num_hidden_layers": dfly_layers,
        "dfly_target_kv_layers": dfly_target_kv,
        "dfly_target_index_layer": dfly_target_index,
        "dfly_intermediate_size": dfly_inter,
        "dfly_block_size": dfly_block_size,
        "dfly_mask_token_id": 1,
        "dfly_context_local_window": 128,
        "dfly_use_mtp_fuse012": True,
        "dfly_enable_logit_correction": True,
        "dfly_enable_hidden_correction": False,
        "dfly_logit_correction_rank": lc_rank,
        "dfly_logit_correction_intermediate_size": lc_inter,
        "dfly_logit_correction_num_slots": dfly_block_size - 1,
        "dfly_enable_confidence_head": True,
        "dfly_confidence_head_with_lc": True,
        "dfly_attn_post_proj_norm": True,
        "dfly_has_own_lm_head": False,
        "dfly_sample_from_anchor": False,
    }
    if is_int4:
        config["quantization_config"] = _build_quantization_config()

    tensors: dict[str, torch.Tensor] = {}
    tensors["model.embed_tokens.weight"] = _rand_bf16(vocab_size, hidden_size)
    tensors["model.norm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
    tensors["model.hc_head.hc_head_fn.weight"] = (
        torch.randn(hc_mult, hc_mult * hidden_size, dtype=torch.float32) * 0.01
    )
    tensors["model.hc_head.hc_head_scale"] = torch.ones(1, dtype=torch.float32) * 0.01
    tensors["model.hc_head.hc_head_base"] = torch.zeros(hc_mult, dtype=torch.float32)
    tensors["lm_head.weight"] = _rand_bf16(vocab_size, hidden_size)

    for i in range(num_layers):
        lp = f"model.layers.{i}"
        is_swa = layer_types[i] == "sliding_attention"
        n_h = swa_heads if is_swa else num_heads
        qk_dim = qk_nope_head_dim + qk_rope_head_dim

        # Attention projections
        _add_linear(tensors, f"{lp}.self_attn.q_a_proj", q_lora_rank, hidden_size, attn_q)
        _add_linear(
            tensors,
            f"{lp}.self_attn.kv_a_proj_with_mqa",
            kv_lora_rank + qk_rope_head_dim,
            hidden_size,
            attn_q,
        )
        tensors[f"{lp}.self_attn.q_a_layernorm.weight"] = torch.ones(
            q_lora_rank, dtype=torch.bfloat16
        )
        tensors[f"{lp}.self_attn.kv_a_layernorm.weight"] = torch.ones(
            kv_lora_rank, dtype=torch.bfloat16
        )
        _add_linear(tensors, f"{lp}.self_attn.q_b_proj", n_h * qk_dim, q_lora_rank, attn_q)
        _add_linear(
            tensors,
            f"{lp}.self_attn.kv_b_proj",
            n_h * (qk_nope_head_dim + v_head_dim),
            kv_lora_rank,
            attn_q,
        )
        _add_linear(
            tensors, f"{lp}.self_attn.linear_gate", n_h * v_head_dim, hidden_size, attn_q
        )
        _add_linear(
            tensors, f"{lp}.self_attn.o_proj", hidden_size, n_h * v_head_dim, attn_q
        )
        tensors[f"{lp}.self_attn.learnable_sink_param"] = torch.zeros(
            n_h, dtype=torch.float32
        )
        tensors[f"{lp}.self_attn.post_proj_norm.weight"] = torch.ones(
            hidden_size, dtype=torch.bfloat16
        )

        # IndexPool on sparse layers
        if not is_swa:
            ip = f"{lp}.self_attn.compressed_indexer"
            _add_linear(tensors, f"{ip}.query_projection", 16 * 128, q_lora_rank, "bf16")
            _add_linear(tensors, f"{ip}.head_weight_projection", 16, hidden_size, "bf16")
            _add_linear(tensors, f"{ip}.token_key_projection", 128, hidden_size, "bf16")
            tensors[f"{ip}.token_key_norm.weight"] = torch.ones(
                128, dtype=torch.bfloat16
            )
            tensors[f"{ip}.key_value_projection.weight"] = (
                torch.randn(128, 128, dtype=torch.float32) * 0.02
            )
            tensors[f"{ip}.key_gate_projection.weight"] = (
                torch.randn(128, 128, dtype=torch.float32) * 0.02
            )
            tensors[f"{ip}.key_norm.weight"] = torch.ones(128, dtype=torch.float32)
            tensors[f"{ip}.intra_group_ape"] = (
                torch.randn(4, 128, dtype=torch.float32) * 0.02
            )

        # Norms + iHC
        tensors[f"{lp}.input_layernorm.weight"] = torch.ones(
            hidden_size, dtype=torch.bfloat16
        )
        tensors[f"{lp}.post_attention_layernorm.weight"] = torch.ones(
            hidden_size, dtype=torch.bfloat16
        )
        for hc_name in ("hc_attn_layer", "hc_mlp_layer"):
            hp = f"{lp}.{hc_name}.hc_pre"
            tensors[f"{hp}.hc_fn.weight"] = (
                torch.randn(2 * hc_mult, hc_mult * hidden_size, dtype=torch.float32)
                * 0.01
            )
            tensors[f"{hp}.hc_scale"] = torch.ones(2, dtype=torch.float32) * 0.01
            tensors[f"{hp}.hc_base"] = torch.zeros(2 * hc_mult, dtype=torch.float32)

        # MLP / LatentMoE
        if mlp_layer_types[i] == "dense":
            _add_linear(tensors, f"{lp}.mlp.gate_proj", dense_inter, hidden_size, dense_q)
            _add_linear(tensors, f"{lp}.mlp.up_proj", dense_inter, hidden_size, dense_q)
            _add_linear(tensors, f"{lp}.mlp.down_proj", hidden_size, dense_inter, dense_q)
            tensors[f"{lp}.mlp.post_fc2_norm.weight"] = torch.ones(
                hidden_size, dtype=torch.bfloat16
            )
        else:
            tensors[f"{lp}.mlp.gate.weight"] = _rand_bf16(num_experts, hidden_size)
            tensors[f"{lp}.mlp.gate.e_score_correction_bias"] = torch.zeros(
                num_experts, dtype=torch.float32
            )
            _add_linear(
                tensors,
                f"{lp}.mlp.routed_expert_down_proj",
                routed_latent,
                hidden_size,
                "bf16",
            )
            _add_linear(
                tensors,
                f"{lp}.mlp.routed_expert_up_proj",
                hidden_size,
                routed_latent,
                "bf16",
            )
            _add_linear(
                tensors,
                f"{lp}.mlp.shared_experts.gate_proj",
                moe_inter,
                hidden_size,
                dense_q,
            )
            _add_linear(
                tensors,
                f"{lp}.mlp.shared_experts.up_proj",
                moe_inter,
                hidden_size,
                dense_q,
            )
            _add_linear(
                tensors,
                f"{lp}.mlp.shared_experts.down_proj",
                hidden_size,
                moe_inter,
                dense_q,
            )
            for e in range(num_experts):
                ep = f"{lp}.mlp.experts.{e}"
                _add_linear(tensors, f"{ep}.gate_proj", moe_inter, routed_latent, expert_q)
                _add_linear(tensors, f"{ep}.up_proj", moe_inter, routed_latent, expert_q)
                _add_linear(tensors, f"{ep}.down_proj", routed_latent, moe_inter, expert_q)
            tensors[f"{lp}.mlp.combine_output_norm.weight"] = torch.ones(
                hidden_size, dtype=torch.bfloat16
            )

        # Engram layer
        if (i + 1) in engram_layer_ids:
            ep = f"{lp}.engram_layer"
            sizes = [p for grp in engram_vocab_sizes[str(i + 1)] for p in grp]
            total_rows = sum(sizes)
            total_width = len(sizes) * engram_head_dim
            tensors[f"{ep}.lookup_table"] = torch.arange(vocab_size, dtype=torch.int32)
            tensors[f"{ep}.multi_head_embedding.embedding.weight"] = _rand_bf16(
                total_rows, engram_head_dim
            )
            for h_idx in range(len(sizes)):
                tensors[f"{ep}.lookup_per_head_norms.{h_idx}.weight"] = torch.ones(
                    engram_head_dim, dtype=torch.bfloat16
                )
            for c_idx in range(hc_mult):
                tensors[f"{ep}.key_projs.{c_idx}.weight"] = _rand_bf16(
                    hidden_size, total_width
                )
                tensors[f"{ep}.key_projs.{c_idx}.bias"] = torch.zeros(
                    hidden_size, dtype=torch.bfloat16
                )
                tensors[f"{ep}.norm_key.{c_idx}.weight"] = torch.ones(
                    hidden_size, dtype=torch.bfloat16
                )
                tensors[f"{ep}.norm_query.{c_idx}.weight"] = torch.ones(
                    hidden_size, dtype=torch.bfloat16
                )
                tensors[f"{ep}.unified_per_hc_scales.{c_idx}"] = torch.ones(
                    hidden_size, dtype=torch.bfloat16
                )
            tensors[f"{ep}.value_proj.weight"] = _rand_bf16(hidden_size, total_width)
            tensors[f"{ep}.value_proj.bias"] = torch.zeros(
                hidden_size, dtype=torch.bfloat16
            )
            tensors[f"{ep}.unified_pre_gamma"] = torch.ones(
                hidden_size, dtype=torch.bfloat16
            )

    # DFly2.1 draft layers
    dp = "model.dfly_layers"
    qk_dim = qk_nope_head_dim + qk_rope_head_dim
    for i in range(dfly_layers):
        lp = f"{dp}.{i}"
        _add_linear(tensors, f"{lp}.self_attn.q_a_proj", q_lora_rank, hidden_size, attn_q)
        _add_linear(
            tensors,
            f"{lp}.self_attn.kv_a_proj_with_mqa",
            kv_lora_rank + qk_rope_head_dim,
            hidden_size,
            attn_q,
        )
        tensors[f"{lp}.self_attn.q_a_layernorm.weight"] = torch.ones(
            q_lora_rank, dtype=torch.bfloat16
        )
        tensors[f"{lp}.self_attn.kv_a_layernorm.weight"] = torch.ones(
            kv_lora_rank, dtype=torch.bfloat16
        )
        _add_linear(
            tensors, f"{lp}.self_attn.q_b_proj", num_heads * qk_dim, q_lora_rank, attn_q
        )
        _add_linear(
            tensors,
            f"{lp}.self_attn.kv_b_proj",
            num_heads * (qk_nope_head_dim + v_head_dim),
            kv_lora_rank,
            attn_q,
        )
        _add_linear(
            tensors,
            f"{lp}.self_attn.linear_gate",
            num_heads * v_head_dim,
            hidden_size,
            attn_q,
        )
        _add_linear(
            tensors, f"{lp}.self_attn.o_proj", hidden_size, num_heads * v_head_dim, attn_q
        )
        tensors[f"{lp}.self_attn.learnable_sink_param"] = torch.zeros(
            num_heads, dtype=torch.bfloat16
        )
        tensors[f"{lp}.self_attn.post_proj_norm.weight"] = torch.ones(
            hidden_size, dtype=torch.bfloat16
        )
        tensors[f"{lp}.input_layernorm.weight"] = torch.ones(
            hidden_size, dtype=torch.bfloat16
        )
        tensors[f"{lp}.post_attention_layernorm.weight"] = torch.ones(
            hidden_size, dtype=torch.bfloat16
        )
        _add_linear(tensors, f"{lp}.mlp.gate_proj", dfly_inter, hidden_size, dense_q)
        _add_linear(tensors, f"{lp}.mlp.up_proj", dfly_inter, hidden_size, dense_q)
        _add_linear(tensors, f"{lp}.mlp.down_proj", hidden_size, dfly_inter, dense_q)

    tensors[f"{dp}.final_norm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
    tensors[f"{dp}.mtp_fusion.enorm.weight"] = torch.ones(
        hidden_size, dtype=torch.bfloat16
    )
    tensors[f"{dp}.mtp_fusion.hnorm.weight"] = torch.ones(
        hidden_size, dtype=torch.bfloat16
    )
    _add_linear(
        tensors, f"{dp}.mtp_fusion.eh_proj", hidden_size, 2 * hidden_size, dense_q
    )
    tensors[f"{dp}.mtp_fusion.gate"] = torch.ones(hidden_size, dtype=torch.bfloat16)
    tensors[f"{dp}.mtp_fusion.gate1"] = torch.ones(hidden_size, dtype=torch.bfloat16)
    tensors[f"{dp}.mtp_fusion.gate2"] = torch.ones(hidden_size, dtype=torch.bfloat16)

    tensors[f"{dp}.logit_correction.hidden_norm.weight"] = torch.ones(
        hidden_size, dtype=torch.bfloat16
    )
    tensors[f"{dp}.logit_correction.embed_norm.weight"] = torch.ones(
        hidden_size, dtype=torch.bfloat16
    )
    _add_linear(
        tensors,
        f"{dp}.logit_correction.gate_proj",
        lc_inter,
        2 * hidden_size,
        lc_q,
    )
    _add_linear(
        tensors,
        f"{dp}.logit_correction.up_proj",
        lc_inter,
        2 * hidden_size,
        lc_q,
    )
    _add_linear(tensors, f"{dp}.logit_correction.down_proj", lc_rank, lc_inter, lc_q)
    _add_linear(tensors, f"{dp}.logit_correction.out_proj", vocab_size, lc_rank, lc_q)
    tensors[f"{dp}.logit_correction.slot_scale"] = torch.ones(
        dfly_block_size - 1, dtype=torch.bfloat16
    )
    tensors[f"{dp}.confidence_head.proj.weight"] = _rand_bf16(1, hidden_size + lc_rank)
    tensors[f"{dp}.confidence_head.proj.bias"] = torch.zeros(1, dtype=torch.bfloat16)

    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_file(tensors, str(output_dir / "model.safetensors"))

    # Minimal tokenizer files so vLLM can load the checkpoint standalone.
    specials = ("<pad>", "<mask>", "<bos>", "<eos>", "[UNK]")
    vocab = {tok: i for i, tok in enumerate(specials)}
    vocab.update({f"<tok_{i}>": i for i in range(len(specials), vocab_size)})
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": i, "content": tok, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
            for i, tok in enumerate(specials)
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    }
    (output_dir / "tokenizer.json").write_text(
        json.dumps(tokenizer, indent=2), encoding="utf-8"
    )
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "[UNK]",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    total_mb = (output_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"Wrote dummy HY4.1-Flash ({mode}) checkpoint to {output_dir} ({total_mb:.1f} MiB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("bf16", "int4"), default="int4")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build_dummy_checkpoint(args.output, args.mode, args.seed)


if __name__ == "__main__":
    main()
