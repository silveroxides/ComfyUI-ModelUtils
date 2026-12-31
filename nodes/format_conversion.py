from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import os
import re

import torch
from comfy.utils import ProgressBar
from comfy_api.latest import io
from unifiedefficientloader import MemoryEfficientSafeOpen

from .artifact_paths import (
    canonical_model_artifact_path,
    list_dual_folder_models,
    resolve_dual_folder_model,
)
from .device_utils import (
    cleanup_after_operation,
    estimate_model_size,
    prepare_for_large_operation,
)
from .quantization_guard import inspect_low_bit_input, write_preserved_tensor
from .uel_io import atomic_uel_writer, stream_work_units


_DIFFUSION_PREFIXES = (
    "model.diffusion_model.",
    "transformer.",
    "unet.",
)

_NATIVE_DIFFUSION_MARKERS = (
    "double_blocks.",
    "single_blocks.",
    "blocks.",
    "joint_blocks.",
    "input_blocks.",
    "single_stream_layers.",
    "single_stream_blocks.",
    "net.",
)

_WAN_ANIMATE_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.block\.(.+)$")

_VAE_DOWN_RESNET_RE = re.compile(r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$")
_VAE_DOWN_DS_RE = re.compile(r"^encoder\.down_blocks\.(\d+)\.downsamplers\.0\.(.+)$")
_VAE_DOWN_FLAT_RE = re.compile(r"^encoder\.down_blocks\.(\d+)\.(.+)$")
_VAE_UP_RESNET_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$")
_VAE_UP_US_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.(.+)$")
_VAE_UP_FLAT_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.(.+)$")
_VAE_MID_RESNET_RE = re.compile(r"^(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.+)$")
_VAE_MID_ATTN_RE = re.compile(r"^(encoder|decoder)\.mid_block\.attentions\.0\.(.+)$")

_WAN3D_RESNET_SUBKEY_MAP = (
    ("norm1.", "residual.0."),
    ("conv1.", "residual.2."),
    ("norm2.", "residual.3."),
    ("conv2.", "residual.6."),
    ("conv_shortcut.", "shortcut."),
)

_COMPANION_TOKENIZER_SPECS: tuple[tuple[str, str], ...] = (
    ("tokenizer.json", "tokenizer_json"),
    ("tekken.json", "tekken_model"),
    ("tokenizer.model", "spiece_model"),
)

_FORMAT_COMPANION_TOKENIZERS: dict[str, tuple[tuple[str, str], ...]] = {
    "hf_gemma4_text_encoder": (("tokenizer.json", "tokenizer_json"),),
    "hf_gemma3_vlm_text_encoder": (("tokenizer.model", "spiece_model"),),
    "hf_mistral3_text_encoder": (("tekken.json", "tekken_model"),),
    "hf_t5_umt5": (("tokenizer.model", "spiece_model"),),
    "hf_rootless_llm_text_encoder": (("tokenizer.model", "spiece_model"),),
    "hf_llm_text_encoder": _COMPANION_TOKENIZER_SPECS,
}

_REQUIRED_EMBEDDED_TOKENIZERS: dict[str, tuple[str, str]] = {
    "hf_gemma4_text_encoder": ("tokenizer.json", "tokenizer_json"),
    "hf_mistral3_text_encoder": ("tekken.json", "tekken_model"),
}

_VISION_PREFIXES = (
    "visual.",
    "vision_tower.",
    "multi_modal_projector.",
    "model.visual.",
    "model.vision_tower.",
    "model.multi_modal_projector.",
)

_RESNET_SUBKEY_MAP = (
    ("norm1.", "in_layers.0."),
    ("conv1.", "in_layers.2."),
    ("time_emb_proj.", "emb_layers.1."),
    ("norm2.", "out_layers.0."),
    ("conv2.", "out_layers.3."),
    ("conv_shortcut.", "skip_connection."),
)

_DIFFUSERS_DOWN_RESNET_RE = re.compile(r"^down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$")
_DIFFUSERS_DOWN_ATTN_RE = re.compile(r"^down_blocks\.(\d+)\.attentions\.(\d+)\.(.+)$")
_DIFFUSERS_DOWN_DS_RE = re.compile(r"^down_blocks\.(\d+)\.downsamplers\.0\.conv\.(.+)$")
_DIFFUSERS_MID_RESNET_RE = re.compile(r"^mid_block\.resnets\.(\d+)\.(.+)$")
_DIFFUSERS_MID_ATTN_RE = re.compile(r"^mid_block\.attentions\.0\.(.+)$")
_DIFFUSERS_UP_RESNET_RE = re.compile(r"^up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$")
_DIFFUSERS_UP_ATTN_RE = re.compile(r"^up_blocks\.(\d+)\.attentions\.(\d+)\.(.+)$")
_DIFFUSERS_UP_US_RE = re.compile(r"^up_blocks\.(\d+)\.upsamplers\.0\.conv\.(.+)$")

_MMDIT_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")
_CLIP_LAYER_RE = re.compile(r"^text_model\.encoder\.layers\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class PassthroughRename:
    """Copy one tensor byte-exact from source key to destination key."""

    src_key: str
    dst_key: str


@dataclass(frozen=True)
class TensorTransform:
    """Combine or transform one or more source tensors into one destination tensor."""

    src_keys: tuple[str, ...]
    dst_key: str
    transform_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor]


ConversionOp = PassthroughRename | TensorTransform


def _strip_known_prefix(key: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _reshape_for_sd_conv2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 2:
        return tensor.unsqueeze(-1).unsqueeze(-1).contiguous()
    return tensor.contiguous()


def _swap_adaln_shift_scale(tensor: torch.Tensor) -> torch.Tensor:
    scale, shift = tensor.chunk(2, dim=0)
    return torch.cat([shift, scale], dim=0).contiguous()


def _cat_qkv_fn(
    q_key: str, k_key: str, v_key: str
) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
    def _fuse(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat(
            [tensors[q_key], tensors[k_key], tensors[v_key]], dim=0
        ).contiguous()

    return _fuse


def _transpose_2d_fn(key: str) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
    def _transpose(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        tensor = tensors[key]
        if tensor.ndim == 2:
            return tensor.transpose(0, 1).contiguous()
        return tensor.contiguous()

    return _transpose


def detect_diffusion_format(keys: Sequence[str]) -> str:
    """Infer diffusion checkpoint format strictly using safetensors header keys."""
    stripped = [_strip_known_prefix(k, _DIFFUSION_PREFIXES) for k in keys]
    has_transformer_blocks = any(k.startswith("transformer_blocks.") for k in stripped)
    has_mmdit_markers = any(
        k.startswith(
            ("pos_embed.", "context_embedder.", "time_text_embed.", "proj_out.")
        )
        for k in stripped
    )
    if has_transformer_blocks and has_mmdit_markers:
        return "diffusers_mmdit"

    has_unet_blocks = any(
        k.startswith(("down_blocks.", "mid_block.", "up_blocks.", "time_embedding."))
        for k in stripped
    )
    has_unet_io = any(
        k.startswith(("conv_in.", "conv_out.", "conv_norm_out.")) for k in stripped
    )
    if has_unet_blocks and has_unet_io:
        return "diffusers_unet"

    if any(k.startswith("blocks.0.block.") for k in stripped):
        return "wan_animate_2_unwrap"

    if any(k.startswith(_DIFFUSION_PREFIXES) for k in keys):
        return "prefix_normalize"

    if any(k.startswith(_NATIVE_DIFFUSION_MARKERS) for k in keys):
        return "diffusion_passthrough"

    raise ValueError(
        "Could not auto-detect diffusion model format from header keys."
    )


def detect_text_encoder_format(keys: Sequence[str]) -> str:
    """Infer text encoder checkpoint format strictly using safetensors header keys."""
    has_t5_encoder = any(
        k.startswith(("encoder.block.", "decoder.block.")) for k in keys
    )
    has_t5_shared = any(
        k in ("shared.weight", "encoder.embed_tokens.weight", "encoder.final_layer_norm.weight")
        for k in keys
    )
    if has_t5_encoder and has_t5_shared:
        return "hf_t5_umt5"

    stripped_clip = [
        _strip_known_prefix(k, ("transformer.", "text_encoder.")) for k in keys
    ]
    if any(k.startswith("text_model.encoder.layers.") for k in stripped_clip):
        if any(k == "text_projection.weight" for k in stripped_clip):
            return "hf_openclip_v2"
        return "hf_clip"

    if any(k.startswith(("visual_tokenizer.vit.", "llm.")) for k in keys):
        return "hf_ovis_2_5_text_encoder"

    has_gemma4_multimodal = any(
        k.startswith(
            (
                "model.audio_tower.",
                "model.vision_tower.",
                "model.vision_embedder.",
                "model.embed_audio.",
                "model.embed_vision.",
            )
        )
        for k in keys
    )
    if has_gemma4_multimodal:
        return "hf_gemma4_text_encoder"

    has_model_lm = any(k.startswith("model.language_model.") for k in keys)
    has_model_visual = any(k.startswith("model.visual.") for k in keys)
    if has_model_visual and has_model_lm:
        return "hf_qwen3vl_text_encoder"
    if has_model_lm:
        return "hf_gemma4_text_encoder"
    if has_model_visual:
        return "hf_qwen3vl_text_encoder"

    has_lm_prefix = any(k.startswith("language_model.") for k in keys)
    has_vision_tower = any(k.startswith("vision_tower.") for k in keys)
    has_pixtral_vision = any(
        k.startswith("vision_tower.transformer.") for k in keys
    )
    if has_lm_prefix and has_vision_tower and not has_pixtral_vision:
        return "hf_gemma3_vlm_text_encoder"

    if any(k.startswith("language_model.model.") for k in keys):
        return "hf_mistral3_text_encoder"

    if any(k.startswith("layers.0.") for k in keys) and not any(
        k.startswith(("model.", "language_model.", "encoder.", "decoder."))
        for k in keys
    ):
        return "hf_rootless_llm_text_encoder"

    has_llm_markers = any(
        k.startswith(
            (
                "model.layers.",
                "model.embed_tokens.",
                "model.norm.",
                "lm_head.",
                *_VISION_PREFIXES,
            )
        )
        for k in keys
    )
    if has_llm_markers:
        return "hf_llm_text_encoder"

    raise ValueError(
        "Could not auto-detect text encoder format from header keys."
    )


def detect_vae_format(keys: Sequence[str]) -> str:
    """Infer VAE checkpoint format strictly using safetensors header keys."""
    stripped = [_strip_known_prefix(k, ("vae.",)) for k in keys]
    has_diffusers_blocks = any(
        k.startswith(("encoder.down_blocks.", "decoder.up_blocks."))
        for k in stripped
    )
    if has_diffusers_blocks:
        if any(
            ("time_conv" in k or "feat_cache" in k or ".resample." in k)
            for k in stripped
        ):
            return "vae_diffusers_wan3d_to_comfy"
        return "vae_diffusers_2d_to_ldm"

    if any(k.startswith("decoder.transformer_blocks.") for k in stripped):
        return "vae_prefix_remap"

    if any(
        k.startswith(
            (
                "encoder.down.",
                "decoder.up.",
                "encoder.downsamples.",
                "decoder.upsamples.",
            )
        )
        for k in stripped
    ):
        return "vae_passthrough"

    raise ValueError("Could not auto-detect VAE format from header keys.")


def _plan_passthrough(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    return [PassthroughRename(src_key=k, dst_key=k) for k in keys], 0


def _plan_wan_animate_2_unwrap(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    ops: list[ConversionOp] = []
    for key in keys:
        sk = _strip_known_prefix(key, _DIFFUSION_PREFIXES)
        m = _WAN_ANIMATE_BLOCK_RE.match(sk)
        if m:
            dst_key = f"blocks.{m.group(1)}.{m.group(2)}"
        else:
            dst_key = sk
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, 0


def _plan_prefix_normalize(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    ops: list[ConversionOp] = []
    for key in keys:
        dst_key = _strip_known_prefix(key, _DIFFUSION_PREFIXES)
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, 0


def _map_resnet_subkey(subkey: str) -> str:
    for src_prefix, dst_prefix in _RESNET_SUBKEY_MAP:
        if subkey.startswith(src_prefix):
            return dst_prefix + subkey[len(src_prefix) :]
    return subkey


def _plan_diffusers_unet(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    stripped_pairs = [(k, _strip_known_prefix(k, ("unet.",))) for k in keys]

    down_resnets: dict[int, set[int]] = {}
    down_has_ds: set[int] = set()
    up_resnets: dict[int, set[int]] = {}
    up_has_attn: dict[tuple[int, int], bool] = {}

    for _, sk in stripped_pairs:
        m = _DIFFUSERS_DOWN_RESNET_RE.match(sk)
        if m:
            down_resnets.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
            continue
        m = _DIFFUSERS_DOWN_DS_RE.match(sk)
        if m:
            down_has_ds.add(int(m.group(1)))
            continue
        m = _DIFFUSERS_UP_RESNET_RE.match(sk)
        if m:
            up_resnets.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
            continue
        m = _DIFFUSERS_UP_ATTN_RE.match(sk)
        if m:
            up_has_attn[(int(m.group(1)), int(m.group(2)))] = True

    down_offsets: dict[int, int] = {}
    cursor = 1
    for block_idx in sorted(down_resnets):
        down_offsets[block_idx] = cursor
        cursor += len(down_resnets[block_idx])
        if block_idx in down_has_ds:
            cursor += 1

    up_offsets: dict[int, int] = {}
    cursor = 0
    for block_idx in sorted(up_resnets):
        up_offsets[block_idx] = cursor
        cursor += len(up_resnets[block_idx])

    top_level_map = {
        "time_embedding.linear_1.weight": "time_embed.0.weight",
        "time_embedding.linear_1.bias": "time_embed.0.bias",
        "time_embedding.linear_2.weight": "time_embed.2.weight",
        "time_embedding.linear_2.bias": "time_embed.2.bias",
        "add_embedding.linear_1.weight": "label_emb.0.0.weight",
        "add_embedding.linear_1.bias": "label_emb.0.0.bias",
        "add_embedding.linear_2.weight": "label_emb.0.2.weight",
        "add_embedding.linear_2.bias": "label_emb.0.2.bias",
        "conv_in.weight": "input_blocks.0.0.weight",
        "conv_in.bias": "input_blocks.0.0.bias",
        "conv_norm_out.weight": "out.0.weight",
        "conv_norm_out.bias": "out.0.bias",
        "conv_out.weight": "out.2.weight",
        "conv_out.bias": "out.2.bias",
    }

    ops: list[ConversionOp] = []
    for src_key, sk in stripped_pairs:
        if sk in top_level_map:
            ops.append(PassthroughRename(src_key=src_key, dst_key=top_level_map[sk]))
            continue

        m = _DIFFUSERS_DOWN_RESNET_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            idx = down_offsets[b] + r
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"input_blocks.{idx}.0.{_map_resnet_subkey(rest)}",
                )
            )
            continue

        m = _DIFFUSERS_DOWN_ATTN_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            idx = down_offsets[b] + r
            dst_key = f"input_blocks.{idx}.1.{rest}"
            if rest.endswith(("proj_attn.weight",)):
                ops.append(
                    TensorTransform(
                        src_keys=(src_key,),
                        dst_key=dst_key,
                        transform_fn=lambda t, k=src_key: _reshape_for_sd_conv2d(t[k]),
                    )
                )
            else:
                ops.append(PassthroughRename(src_key=src_key, dst_key=dst_key))
            continue

        m = _DIFFUSERS_DOWN_DS_RE.match(sk)
        if m:
            b, rest = int(m.group(1)), m.group(2)
            idx = down_offsets[b] + len(down_resnets.get(b, ()))
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"input_blocks.{idx}.0.op.{rest}",
                )
            )
            continue

        m = _DIFFUSERS_MID_RESNET_RE.match(sk)
        if m:
            r, rest = int(m.group(1)), m.group(2)
            mid_slot = 0 if r == 0 else 2
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"middle_block.{mid_slot}.{_map_resnet_subkey(rest)}",
                )
            )
            continue

        m = _DIFFUSERS_MID_ATTN_RE.match(sk)
        if m:
            rest = m.group(1)
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"middle_block.1.{rest}",
                )
            )
            continue

        m = _DIFFUSERS_UP_RESNET_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            idx = up_offsets[b] + r
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"output_blocks.{idx}.0.{_map_resnet_subkey(rest)}",
                )
            )
            continue

        m = _DIFFUSERS_UP_ATTN_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            idx = up_offsets[b] + r
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"output_blocks.{idx}.1.{rest}",
                )
            )
            continue

        m = _DIFFUSERS_UP_US_RE.match(sk)
        if m:
            b, rest = int(m.group(1)), m.group(2)
            last_r = max(up_resnets.get(b, {0}))
            idx = up_offsets[b] + last_r
            slot = 2 if up_has_attn.get((b, last_r), False) else 1
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"output_blocks.{idx}.{slot}.conv.{rest}",
                )
            )
            continue

        ops.append(PassthroughRename(src_key=src_key, dst_key=sk))

    return ops, 0


def _plan_diffusers_mmdit(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    stripped_to_src: dict[str, str] = {}
    ordered_stripped: list[str] = []
    for k in keys:
        sk = _strip_known_prefix(k, ("transformer.",))
        stripped_to_src[sk] = k
        ordered_stripped.append(sk)

    top_map = {
        "pos_embed.proj.weight": "x_embedder.proj.weight",
        "pos_embed.proj.bias": "x_embedder.proj.bias",
        "pos_embed.pos_embed": "pos_embed",
        "context_embedder.weight": "context_embedder.weight",
        "context_embedder.bias": "context_embedder.bias",
        "time_text_embed.timestep_embedder.linear_1.weight": "t_embedder.mlp.0.weight",
        "time_text_embed.timestep_embedder.linear_1.bias": "t_embedder.mlp.0.bias",
        "time_text_embed.timestep_embedder.linear_2.weight": "t_embedder.mlp.2.weight",
        "time_text_embed.timestep_embedder.linear_2.bias": "t_embedder.mlp.2.bias",
        "time_text_embed.text_embedder.linear_1.weight": "y_embedder.mlp.0.weight",
        "time_text_embed.text_embedder.linear_1.bias": "y_embedder.mlp.0.bias",
        "time_text_embed.text_embedder.linear_2.weight": "y_embedder.mlp.2.weight",
        "time_text_embed.text_embedder.linear_2.bias": "y_embedder.mlp.2.bias",
        "proj_out.weight": "final_layer.linear.weight",
        "proj_out.bias": "final_layer.linear.bias",
    }

    block_passthrough_map = {
        "attn.to_out.0.weight": "x_block.attn.proj.weight",
        "attn.to_out.0.bias": "x_block.attn.proj.bias",
        "attn.to_add_out.weight": "context_block.attn.proj.weight",
        "attn.to_add_out.bias": "context_block.attn.proj.bias",
        "attn.norm_q.weight": "x_block.attn.ln_q.weight",
        "attn.norm_k.weight": "x_block.attn.ln_k.weight",
        "attn.norm_added_q.weight": "context_block.attn.ln_q.weight",
        "attn.norm_added_k.weight": "context_block.attn.ln_k.weight",
        "norm1.linear.weight": "x_block.adaLN_modulation.1.weight",
        "norm1.linear.bias": "x_block.adaLN_modulation.1.bias",
        "norm1_context.linear.weight": "context_block.adaLN_modulation.1.weight",
        "norm1_context.linear.bias": "context_block.adaLN_modulation.1.bias",
        "ff.net.0.proj.weight": "x_block.mlp.fc1.weight",
        "ff.net.0.proj.bias": "x_block.mlp.fc1.bias",
        "ff.net.2.weight": "x_block.mlp.fc2.weight",
        "ff.net.2.bias": "x_block.mlp.fc2.bias",
        "ff_context.net.0.proj.weight": "context_block.mlp.fc1.weight",
        "ff_context.net.0.proj.bias": "context_block.mlp.fc1.bias",
        "ff_context.net.2.weight": "context_block.mlp.fc2.weight",
        "ff_context.net.2.bias": "context_block.mlp.fc2.bias",
        "attn2.to_out.0.weight": "x_block.attn2.proj.weight",
        "attn2.to_out.0.bias": "x_block.attn2.proj.bias",
        "attn2.norm_q.weight": "x_block.attn2.ln_q.weight",
        "attn2.norm_k.weight": "x_block.attn2.ln_k.weight",
    }

    qkv_groups = (
        ("attn.to_q", "attn.to_k", "attn.to_v", "x_block.attn.qkv"),
        (
            "attn.add_q_proj",
            "attn.add_k_proj",
            "attn.add_v_proj",
            "context_block.attn.qkv",
        ),
        ("attn2.to_q", "attn2.to_k", "attn2.to_v", "x_block.attn2.qkv"),
    )

    consumed: set[str] = set()
    ops: list[ConversionOp] = []

    for sk in ordered_stripped:
        if sk in consumed:
            continue
        src_key = stripped_to_src[sk]

        if sk in ("norm_out.linear.weight", "norm_out.linear.bias"):
            suffix = sk.rsplit(".", 1)[-1]
            consumed.add(sk)
            ops.append(
                TensorTransform(
                    src_keys=(src_key,),
                    dst_key=f"final_layer.adaLN_modulation.1.{suffix}",
                    transform_fn=lambda t, k=src_key: _swap_adaln_shift_scale(t[k]),
                )
            )
            continue

        if sk in top_map:
            consumed.add(sk)
            ops.append(PassthroughRename(src_key=src_key, dst_key=top_map[sk]))
            continue

        m = _MMDIT_BLOCK_RE.match(sk)
        if m:
            block_idx, rest = m.group(1), m.group(2)
            matched_qkv = False
            for q_pre, k_pre, v_pre, dst_pre in qkv_groups:
                for suffix in ("weight", "bias"):
                    q_sk = f"transformer_blocks.{block_idx}.{q_pre}.{suffix}"
                    k_sk = f"transformer_blocks.{block_idx}.{k_pre}.{suffix}"
                    v_sk = f"transformer_blocks.{block_idx}.{v_pre}.{suffix}"
                    if sk in (q_sk, k_sk, v_sk):
                        if (
                            q_sk in stripped_to_src
                            and k_sk in stripped_to_src
                            and v_sk in stripped_to_src
                        ):
                            consumed.update((q_sk, k_sk, v_sk))
                            q_src = stripped_to_src[q_sk]
                            k_src = stripped_to_src[k_sk]
                            v_src = stripped_to_src[v_sk]
                            ops.append(
                                TensorTransform(
                                    src_keys=(q_src, k_src, v_src),
                                    dst_key=f"joint_blocks.{block_idx}.{dst_pre}.{suffix}",
                                    transform_fn=_cat_qkv_fn(q_src, k_src, v_src),
                                )
                            )
                            matched_qkv = True
                        break
                if matched_qkv:
                    break
            if matched_qkv:
                continue

            if rest in block_passthrough_map:
                consumed.add(sk)
                ops.append(
                    PassthroughRename(
                        src_key=src_key,
                        dst_key=f"joint_blocks.{block_idx}.{block_passthrough_map[rest]}",
                    )
                )
                continue

        consumed.add(sk)
        ops.append(PassthroughRename(src_key=src_key, dst_key=sk))

    return ops, 0


_GEMMA4_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("model.language_model.", "model."),
    ("model.audio_tower.", "audio_model."),
    ("model.vision_tower.", "vision_model."),
    ("model.vision_embedder.", "vision_model."),
    ("model.embed_audio.", "audio_projector."),
    ("model.embed_vision.", "multi_modal_projector."),
)

_GEMMA4_VISION_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "model.vision_embedder.",
    "model.embed_vision.",
)


def _plan_hf_gemma4_text_encoder(
    keys: Sequence[str],
    *,
    keep_vision_weights: bool = True,
    keep_lm_head: bool = True,
) -> tuple[list[ConversionOp], int]:
    """Map official Hugging Face Gemma 4 multimodal prefixes to ComfyUI layout."""
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if not keep_vision_weights and key.startswith(_GEMMA4_VISION_PREFIXES):
            dropped += 1
            continue
        if not keep_lm_head and key in ("lm_head.weight", "lm_head.bias"):
            dropped += 1
            continue

        dst_key = key
        for src_prefix, dst_prefix in _GEMMA4_PREFIX_MAP:
            if key.startswith(src_prefix):
                dst_key = dst_prefix + key[len(src_prefix) :]
                break
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, dropped


def _find_companion_tokenizer_file(input_path: str, filename: str) -> str | None:
    """Locate a companion tokenizer file next to a fused or sharded checkpoint."""
    stem_candidate = f"{os.path.splitext(input_path)[0]}.{filename}"
    if os.path.isfile(stem_candidate):
        return stem_candidate
    dir_candidate = os.path.join(os.path.dirname(input_path), filename)
    if os.path.isfile(dir_candidate):
        return dir_candidate
    return None


def _plan_hf_ovis_2_5_text_encoder(
    keys: Sequence[str],
    *,
    keep_vision_weights: bool = True,
    keep_lm_head: bool = True,
) -> tuple[list[ConversionOp], int]:
    """Strip Ovis 2.5 visual_tokenizer.vit. and llm. prefixes to root."""
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if not keep_vision_weights and key.startswith("visual_tokenizer."):
            dropped += 1
            continue
        if not keep_lm_head and key in (
            "lm_head.weight",
            "lm_head.bias",
            "llm.lm_head.weight",
            "llm.lm_head.bias",
        ):
            dropped += 1
            continue

        if key.startswith("visual_tokenizer.vit."):
            dst_key = key[len("visual_tokenizer.vit.") :]
        elif key.startswith("llm."):
            dst_key = key[len("llm.") :]
        else:
            dst_key = key
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, dropped


def _plan_hf_gemma3_vlm_text_encoder(
    keys: Sequence[str],
    *,
    keep_vision_weights: bool = True,
    keep_lm_head: bool = True,
) -> tuple[list[ConversionOp], int]:
    """Strip Gemma 3 VLM language_model. and vision_tower. prefixes to root."""
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if not keep_vision_weights and key.startswith(
            ("vision_tower.", "multi_modal_projector.")
        ):
            dropped += 1
            continue
        if not keep_lm_head and key in (
            "lm_head.weight",
            "lm_head.bias",
            "language_model.lm_head.weight",
            "language_model.lm_head.bias",
        ):
            dropped += 1
            continue

        if key.startswith("language_model."):
            dst_key = key[len("language_model.") :]
        elif key.startswith("vision_tower."):
            dst_key = key[len("vision_tower.") :]
        else:
            dst_key = key
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, dropped


def _plan_hf_mistral3_text_encoder(
    keys: Sequence[str],
    *,
    keep_vision_weights: bool = True,
    keep_lm_head: bool = True,
) -> tuple[list[ConversionOp], int]:
    """Strip Mistral 3 language_model. prefix while preserving vision/projector keys."""
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if not keep_vision_weights and key.startswith(
            ("vision_tower.", "multi_modal_projector.")
        ):
            dropped += 1
            continue
        if not keep_lm_head and key in (
            "lm_head.weight",
            "lm_head.bias",
            "language_model.lm_head.weight",
            "language_model.lm_head.bias",
        ):
            dropped += 1
            continue

        if key.startswith("language_model."):
            dst_key = key[len("language_model.") :]
        else:
            dst_key = key
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, dropped


def _plan_hf_qwen3vl_text_encoder(
    keys: Sequence[str],
    *,
    keep_vision_weights: bool = True,
    keep_lm_head: bool = True,
) -> tuple[list[ConversionOp], int]:
    """Map Qwen3-VL model.language_model. -> model. and model.visual. -> visual."""
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if not keep_vision_weights and key.startswith(("model.visual.", "visual.")):
            dropped += 1
            continue
        if not keep_lm_head and key in ("lm_head.weight", "lm_head.bias"):
            dropped += 1
            continue

        if key.startswith("model.language_model."):
            dst_key = "model." + key[len("model.language_model.") :]
        elif key.startswith("model.visual."):
            dst_key = "visual." + key[len("model.visual.") :]
        else:
            dst_key = key
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, dropped


def _plan_hf_rootless_llm_text_encoder(
    keys: Sequence[str],
    *,
    keep_vision_weights: bool = True,
    keep_lm_head: bool = True,
) -> tuple[list[ConversionOp], int]:
    """Prefix rootless LLM tensors (layers.0.*, embed_tokens.*, norm.*) with model."""
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if not keep_vision_weights and key.startswith(_VISION_PREFIXES):
            dropped += 1
            continue
        if not keep_lm_head and key in ("lm_head.weight", "lm_head.bias"):
            dropped += 1
            continue

        if key in (
            "lm_head.weight",
            "lm_head.bias",
            "spiece_model",
            "tokenizer_json",
            "tekken_model",
        ) or key.startswith("model."):
            dst_key = key
        else:
            dst_key = "model." + key
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, dropped


def _plan_hf_llm_text_encoder(
    keys: Sequence[str],
    *,
    keep_vision_weights: bool,
    keep_lm_head: bool,
) -> tuple[list[ConversionOp], int]:
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if not keep_vision_weights and key.startswith(_VISION_PREFIXES):
            dropped += 1
            continue
        if not keep_lm_head and (
            key in ("lm_head.weight", "lm_head.bias")
            or key.startswith("language_model.lm_head.")
        ):
            dropped += 1
            continue

        if key.startswith("language_model.model."):
            dst_key = "model." + key[len("language_model.model.") :]
        elif key.startswith("language_model.lm_head."):
            dst_key = "lm_head." + key[len("language_model.lm_head.") :]
        elif key.startswith(("layers.", "embed_tokens.", "norm.")):
            dst_key = "model." + key
        else:
            dst_key = key

        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, dropped


def _map_vae_resnet_subkey(subkey: str) -> str:
    if subkey.startswith("conv_shortcut."):
        return "nin_shortcut." + subkey[len("conv_shortcut.") :]
    return subkey


def _map_wan3d_resnet_subkey(subkey: str) -> str:
    for src_prefix, dst_prefix in _WAN3D_RESNET_SUBKEY_MAP:
        if subkey.startswith(src_prefix):
            return dst_prefix + subkey[len(src_prefix) :]
    return subkey


def _plan_vae_diffusers_2d_to_ldm(
    keys: Sequence[str],
) -> tuple[list[ConversionOp], int]:
    """Convert Diffusers 2D AutoencoderKL weights to ComfyUI LDM VAE layout."""
    stripped_pairs = [(k, _strip_known_prefix(k, ("vae.",))) for k in keys]

    up_indices: set[int] = set()
    for _, sk in stripped_pairs:
        m = _VAE_UP_RESNET_RE.match(sk) or _VAE_UP_US_RE.match(sk)
        if m:
            up_indices.add(int(m.group(1)))
    max_up_idx = max(up_indices) if up_indices else 0

    attn_proj_map = {
        "to_q": "q",
        "to_k": "k",
        "to_v": "v",
        "to_out.0": "proj_out",
        "query": "q",
        "key": "k",
        "value": "v",
        "proj_attn": "proj_out",
    }

    ops: list[ConversionOp] = []
    for src_key, sk in stripped_pairs:
        if sk.startswith("encoder.conv_norm_out."):
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key="encoder.norm_out." + sk[len("encoder.conv_norm_out.") :],
                )
            )
            continue
        if sk.startswith("decoder.conv_norm_out."):
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key="decoder.norm_out." + sk[len("decoder.conv_norm_out.") :],
                )
            )
            continue

        m = _VAE_DOWN_RESNET_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"encoder.down.{b}.block.{r}.{_map_vae_resnet_subkey(rest)}",
                )
            )
            continue

        m = _VAE_DOWN_DS_RE.match(sk)
        if m:
            b, rest = int(m.group(1)), m.group(2)
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"encoder.down.{b}.downsample.{rest}",
                )
            )
            continue

        m = _VAE_UP_RESNET_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            ldm_b = max_up_idx - b
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"decoder.up.{ldm_b}.block.{r}.{_map_vae_resnet_subkey(rest)}",
                )
            )
            continue

        m = _VAE_UP_US_RE.match(sk)
        if m:
            b, rest = int(m.group(1)), m.group(2)
            ldm_b = max_up_idx - b
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"decoder.up.{ldm_b}.upsample.{rest}",
                )
            )
            continue

        m = _VAE_MID_RESNET_RE.match(sk)
        if m:
            side, r, rest = m.group(1), int(m.group(2)), m.group(3)
            block_name = "block_1" if r == 0 else "block_2"
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"{side}.mid.{block_name}.{_map_vae_resnet_subkey(rest)}",
                )
            )
            continue

        m = _VAE_MID_ATTN_RE.match(sk)
        if m:
            side, rest = m.group(1), m.group(2)
            if rest.startswith("group_norm."):
                ops.append(
                    PassthroughRename(
                        src_key=src_key,
                        dst_key=f"{side}.mid.attn_1.norm.{rest[len('group_norm.'):]}",
                    )
                )
                continue
            matched_proj = False
            for src_proj, dst_proj in attn_proj_map.items():
                prefix = f"{src_proj}."
                if rest.startswith(prefix):
                    suffix = rest[len(prefix) :]
                    dst_key = f"{side}.mid.attn_1.{dst_proj}.{suffix}"
                    if suffix == "weight":
                        ops.append(
                            TensorTransform(
                                src_keys=(src_key,),
                                dst_key=dst_key,
                                transform_fn=lambda t, k=src_key: _reshape_for_sd_conv2d(
                                    t[k]
                                ),
                            )
                        )
                    else:
                        ops.append(PassthroughRename(src_key=src_key, dst_key=dst_key))
                    matched_proj = True
                    break
            if matched_proj:
                continue

        ops.append(PassthroughRename(src_key=src_key, dst_key=sk))

    return ops, 0


def _plan_vae_diffusers_wan3d_to_comfy(
    keys: Sequence[str],
) -> tuple[list[ConversionOp], int]:
    """Convert Diffusers 3D AutoencoderKLWan weights to ComfyUI Wan 3D VAE layout."""
    stripped_pairs = [(k, _strip_known_prefix(k, ("vae.",))) for k in keys]

    nested_down_resnets: dict[int, set[int]] = {}
    nested_down_ds: set[int] = set()
    nested_up_resnets: dict[int, set[int]] = {}
    nested_up_us: set[int] = set()
    for _, sk in stripped_pairs:
        m = _VAE_DOWN_RESNET_RE.match(sk)
        if m:
            nested_down_resnets.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
            continue
        m = _VAE_DOWN_DS_RE.match(sk)
        if m:
            nested_down_ds.add(int(m.group(1)))
            continue
        m = _VAE_UP_RESNET_RE.match(sk)
        if m:
            nested_up_resnets.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
            continue
        m = _VAE_UP_US_RE.match(sk)
        if m:
            nested_up_us.add(int(m.group(1)))

    down_offsets: dict[int, int] = {}
    cursor = 0
    for b in sorted(nested_down_resnets.keys() | nested_down_ds):
        down_offsets[b] = cursor
        cursor += len(nested_down_resnets.get(b, ()))
        if b in nested_down_ds:
            cursor += 1

    up_offsets: dict[int, int] = {}
    cursor = 0
    for b in sorted(nested_up_resnets.keys() | nested_up_us):
        up_offsets[b] = cursor
        cursor += len(nested_up_resnets.get(b, ()))
        if b in nested_up_us:
            cursor += 1

    top_prefix_map = (
        ("quant_conv.", "conv1."),
        ("post_quant_conv.", "conv2."),
        ("encoder.conv_in.", "encoder.conv1."),
        ("encoder.norm_out.", "encoder.head.0."),
        ("encoder.conv_out.", "encoder.head.2."),
        ("decoder.conv_in.", "decoder.conv1."),
        ("decoder.norm_out.", "decoder.head.0."),
        ("decoder.conv_out.", "decoder.head.2."),
    )

    ops: list[ConversionOp] = []
    for src_key, sk in stripped_pairs:
        mapped_top = False
        for src_pre, dst_pre in top_prefix_map:
            if sk.startswith(src_pre):
                ops.append(
                    PassthroughRename(
                        src_key=src_key,
                        dst_key=dst_pre + sk[len(src_pre) :],
                    )
                )
                mapped_top = True
                break
        if mapped_top:
            continue

        m = _VAE_MID_RESNET_RE.match(sk)
        if m:
            side, r, rest = m.group(1), int(m.group(2)), m.group(3)
            mid_slot = 0 if r == 0 else 2
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"{side}.middle.{mid_slot}.{_map_wan3d_resnet_subkey(rest)}",
                )
            )
            continue

        m = _VAE_MID_ATTN_RE.match(sk)
        if m:
            side, rest = m.group(1), m.group(2)
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"{side}.middle.1.{rest}",
                )
            )
            continue

        m = _VAE_DOWN_RESNET_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            idx = down_offsets[b] + r
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"encoder.downsamples.{idx}.{_map_wan3d_resnet_subkey(rest)}",
                )
            )
            continue

        m = _VAE_DOWN_DS_RE.match(sk)
        if m:
            b, rest = int(m.group(1)), m.group(2)
            idx = down_offsets[b] + len(nested_down_resnets.get(b, ()))
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"encoder.downsamples.{idx}.{rest}",
                )
            )
            continue

        m = _VAE_DOWN_FLAT_RE.match(sk)
        if m:
            idx, rest = int(m.group(1)), m.group(2)
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"encoder.downsamples.{idx}.{_map_wan3d_resnet_subkey(rest)}",
                )
            )
            continue

        m = _VAE_UP_RESNET_RE.match(sk)
        if m:
            b, r, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            idx = up_offsets[b] + r
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"decoder.upsamples.{idx}.{_map_wan3d_resnet_subkey(rest)}",
                )
            )
            continue

        m = _VAE_UP_US_RE.match(sk)
        if m:
            b, rest = int(m.group(1)), m.group(2)
            idx = up_offsets[b] + len(nested_up_resnets.get(b, ()))
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"decoder.upsamples.{idx}.{rest}",
                )
            )
            continue

        m = _VAE_UP_FLAT_RE.match(sk)
        if m:
            idx, rest = int(m.group(1)), m.group(2)
            ops.append(
                PassthroughRename(
                    src_key=src_key,
                    dst_key=f"decoder.upsamples.{idx}.{_map_wan3d_resnet_subkey(rest)}",
                )
            )
            continue

        ops.append(PassthroughRename(src_key=src_key, dst_key=sk))

    return ops, 0


def _plan_vae_prefix_remap(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    """Remap decoder.transformer_blocks. -> decoder.blocks. for MiniMax-H3 SOL VAE."""
    ops: list[ConversionOp] = []
    for key in keys:
        sk = _strip_known_prefix(key, ("vae.",))
        if sk.startswith("decoder.transformer_blocks."):
            dst_key = "decoder.blocks." + sk[len("decoder.transformer_blocks.") :]
        else:
            dst_key = sk
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, 0


def _plan_hf_t5_umt5(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    ops: list[ConversionOp] = []
    dropped = 0
    for key in keys:
        if key.startswith(("decoder.", "lm_head.")):
            dropped += 1
            continue
        ops.append(PassthroughRename(src_key=key, dst_key=key))
    return ops, dropped


def _plan_hf_clip(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    ops: list[ConversionOp] = []
    for key in keys:
        stripped = _strip_known_prefix(key, ("transformer.", "text_encoder."))
        if stripped.startswith("text_model."):
            dst_key = f"transformer.{stripped}"
        else:
            dst_key = stripped
        ops.append(PassthroughRename(src_key=key, dst_key=dst_key))
    return ops, 0


def _plan_hf_openclip_v2(keys: Sequence[str]) -> tuple[list[ConversionOp], int]:
    stripped_to_src: dict[str, str] = {}
    ordered_stripped: list[str] = []
    for k in keys:
        sk = _strip_known_prefix(k, ("transformer.", "text_encoder."))
        stripped_to_src[sk] = k
        ordered_stripped.append(sk)

    top_passthrough = {
        "text_model.embeddings.token_embedding.weight": "token_embedding.weight",
        "text_model.embeddings.position_embedding.weight": "positional_embedding",
        "text_model.final_layer_norm.weight": "ln_final.weight",
        "text_model.final_layer_norm.bias": "ln_final.bias",
    }

    layer_passthrough = {
        "self_attn.out_proj.weight": "attn.out_proj.weight",
        "self_attn.out_proj.bias": "attn.out_proj.bias",
        "layer_norm1.weight": "ln_1.weight",
        "layer_norm1.bias": "ln_1.bias",
        "layer_norm2.weight": "ln_2.weight",
        "layer_norm2.bias": "ln_2.bias",
        "mlp.fc1.weight": "mlp.c_fc.weight",
        "mlp.fc1.bias": "mlp.c_fc.bias",
        "mlp.fc2.weight": "mlp.c_proj.weight",
        "mlp.fc2.bias": "mlp.c_proj.bias",
    }

    consumed: set[str] = set()
    ops: list[ConversionOp] = []

    for sk in ordered_stripped:
        if sk in consumed:
            continue
        src_key = stripped_to_src[sk]

        if sk == "text_projection.weight":
            consumed.add(sk)
            ops.append(
                TensorTransform(
                    src_keys=(src_key,),
                    dst_key="text_projection",
                    transform_fn=_transpose_2d_fn(src_key),
                )
            )
            continue

        if sk in top_passthrough:
            consumed.add(sk)
            ops.append(PassthroughRename(src_key=src_key, dst_key=top_passthrough[sk]))
            continue

        m = _CLIP_LAYER_RE.match(sk)
        if m:
            layer_idx, rest = m.group(1), m.group(2)
            matched_qkv = False
            for suffix in ("weight", "bias"):
                q_sk = f"text_model.encoder.layers.{layer_idx}.self_attn.q_proj.{suffix}"
                k_sk = f"text_model.encoder.layers.{layer_idx}.self_attn.k_proj.{suffix}"
                v_sk = f"text_model.encoder.layers.{layer_idx}.self_attn.v_proj.{suffix}"
                if sk in (q_sk, k_sk, v_sk):
                    if (
                        q_sk in stripped_to_src
                        and k_sk in stripped_to_src
                        and v_sk in stripped_to_src
                    ):
                        consumed.update((q_sk, k_sk, v_sk))
                        q_src = stripped_to_src[q_sk]
                        k_src = stripped_to_src[k_sk]
                        v_src = stripped_to_src[v_sk]
                        ops.append(
                            TensorTransform(
                                src_keys=(q_src, k_src, v_src),
                                dst_key=f"transformer.resblocks.{layer_idx}.attn.in_proj_{suffix}",
                                transform_fn=_cat_qkv_fn(q_src, k_src, v_src),
                            )
                        )
                        matched_qkv = True
                    break
            if matched_qkv:
                continue

            if rest in layer_passthrough:
                consumed.add(sk)
                ops.append(
                    PassthroughRename(
                        src_key=src_key,
                        dst_key=f"transformer.resblocks.{layer_idx}.{layer_passthrough[rest]}",
                    )
                )
                continue

        consumed.add(sk)
        ops.append(PassthroughRename(src_key=src_key, dst_key=sk))

    return ops, 0


def _extract_loaded_tensors(
    loaded: dict,
    expected_keys: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    return {key: loaded[("src", key)] for key in expected_keys}


def _execute_streaming_conversion(
    *,
    input_path: str,
    output_path: str,
    model_label: str,
    operation_name: str,
    detected_format: str,
    ops: Sequence[ConversionOp],
    dropped_count: int,
) -> str:
    passthrough_ops = [op for op in ops if isinstance(op, PassthroughRename)]
    transform_ops = [op for op in ops if isinstance(op, TensorTransform)]

    prepare_for_large_operation(estimate_model_size(input_path) * 1.2)
    try:
        with MemoryEfficientSafeOpen(input_path, low_memory=True) as handler:
            if transform_ops:
                low_bit_keys = inspect_low_bit_input(
                    handler,
                    label=model_label,
                    operation=operation_name,
                )
                blocked = sorted(
                    {
                        src_key
                        for op in transform_ops
                        for src_key in op.src_keys
                        if src_key in low_bit_keys
                    }
                )
                if blocked:
                    sample = ", ".join(blocked[:5])
                    raise ValueError(
                        f"[{operation_name}] {model_label} contains low-bit tensors "
                        f"required for structural conversion ({sample}); "
                        "low-bit structural transforms are unsupported."
                    )

            metadata = dict(handler.metadata() or {})
            dst_keys = {op.dst_key for op in ops}
            required_tok = _REQUIRED_EMBEDDED_TOKENIZERS.get(detected_format)
            if required_tok is not None:
                req_filename, req_tensor_key = required_tok
                if req_tensor_key not in dst_keys and _find_companion_tokenizer_file(
                    input_path, req_filename
                ) is None:
                    raise FileNotFoundError(
                        f"[{operation_name}] {detected_format} requires embedded '{req_tensor_key}' "
                        f"for ComfyUI to load the tokenizer, but it is not embedded in {model_label} "
                        f"and no '{req_filename}' was found next to the file. "
                        f"Fuse the repo with TransformersShardDownloadAndFuse (which embeds '{req_tensor_key}' "
                        f"directly inside the safetensors) or place '{req_filename}' next to the input file."
                    )

            pbar = ProgressBar(max(len(ops), 1))
            tokenizer_notes: list[str] = []

            with atomic_uel_writer(output_path, metadata=metadata) as writer:
                for op in passthrough_ops:
                    write_preserved_tensor(
                        writer,
                        op.src_key,
                        handler,
                        output_key=op.dst_key,
                        force_raw=True,
                    )
                    pbar.update(1)

                if transform_ops:
                    op_by_dst = {op.dst_key: op for op in transform_ops}
                    work_units = [
                        (op.dst_key, {"src": list(op.src_keys)})
                        for op in transform_ops
                    ]
                    for dst_key, loaded in stream_work_units(
                        {"src": handler},
                        work_units,
                        pin_memory=False,
                    ):
                        op = op_by_dst[dst_key]
                        src_tensors = _extract_loaded_tensors(loaded, op.src_keys)
                        result = op.transform_fn(src_tensors)
                        writer.write(dst_key, result.cpu().contiguous())
                        del result, src_tensors
                        pbar.update(1)

                tokenizer_specs = _FORMAT_COMPANION_TOKENIZERS.get(
                    detected_format, ()
                )
                if tokenizer_specs:
                    dst_keys = {op.dst_key for op in ops}
                    for filename, tensor_key in tokenizer_specs:
                        if tensor_key in dst_keys:
                            tokenizer_notes.append(
                                f"{tensor_key}: already present in checkpoint"
                            )
                            continue
                        tokenizer_path = _find_companion_tokenizer_file(
                            input_path, filename
                        )
                        if tokenizer_path is not None:
                            with open(tokenizer_path, "rb") as tf:
                                raw_bytes = tf.read()
                            tokenizer_tensor = torch.frombuffer(
                                bytearray(raw_bytes), dtype=torch.uint8
                            )
                            writer.write(tensor_key, tokenizer_tensor)
                            tokenizer_notes.append(
                                f"{tensor_key}: embedded from {tokenizer_path} ({len(raw_bytes)} bytes)"
                            )
                        elif detected_format == "hf_gemma4_text_encoder":
                            tokenizer_notes.append(
                                f"{tensor_key}: not found (no companion {filename} next to input)"
                            )
    finally:
        cleanup_after_operation()

    report = (
        f"Format: {detected_format}\n"
        f"Saved: {output_path}\n"
        f"Passthrough tensors: {len(passthrough_ops)}\n"
        f"Transformed tensors: {len(transform_ops)}\n"
        f"Dropped tensors: {dropped_count}"
    )
    if tokenizer_notes:
        report += "\nTokenizer: " + "; ".join(tokenizer_notes)
    return report


class DiffusionModelFormatConvert(io.ComfyNode):
    """Convert a Diffusers or prefixed diffusion checkpoint into standalone ComfyUI format."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="DiffusionModelFormatConvert",
            display_name="Diffusion Model Format Convert",
            category="ModelUtils/Conversion",
            description=(
                "Convert a diffusion model from Diffusers layout or prefixed checkpoint keys "
                "into a standalone ComfyUI diffusion model file saved in models/diffusion_models."
            ),
            is_output_node=True,
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=list_dual_folder_models("diffusion_models", "diffusers"),
                    tooltip=(
                        "Source safetensors model from models/diffusion_models or models/diffusers. "
                        "Entries from models/diffusers are prefixed with diffusers/."
                    ),
                ),
                io.String.Input(
                    "output_filename",
                    default="converted_diffusion_model",
                    multiline=False,
                    tooltip=(
                        "Output filename (with or without .safetensors) saved inside "
                        "models/diffusion_models."
                    ),
                ),
            ],
            outputs=[
                io.AnyType.Output(
                    display_name="output_path",
                    tooltip="Full path to the converted diffusion model file in models/diffusion_models.",
                ),
                io.String.Output(
                    display_name="conversion_report",
                    tooltip="Summary showing detected format, saved path, and tensor counts.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        output_filename: str,
    ) -> io.NodeOutput:
        input_path = resolve_dual_folder_model(
            model_name, "diffusion_models", "diffusers"
        )
        output_path, _ = canonical_model_artifact_path(
            "diffusion_models", output_filename
        )

        with MemoryEfficientSafeOpen(input_path, low_memory=True) as handler:
            keys = list(handler.keys())

        resolved_format = detect_diffusion_format(keys)
        if resolved_format == "diffusers_unet":
            ops, dropped = _plan_diffusers_unet(keys)
        elif resolved_format == "diffusers_mmdit":
            ops, dropped = _plan_diffusers_mmdit(keys)
        elif resolved_format == "wan_animate_2_unwrap":
            ops, dropped = _plan_wan_animate_2_unwrap(keys)
        elif resolved_format == "prefix_normalize":
            ops, dropped = _plan_prefix_normalize(keys)
        elif resolved_format == "diffusion_passthrough":
            ops, dropped = _plan_passthrough(keys)
        else:
            raise ValueError(f"Unsupported diffusion format: {resolved_format}")

        report = _execute_streaming_conversion(
            input_path=input_path,
            output_path=output_path,
            model_label=model_name,
            operation_name="DiffusionModelFormatConvert",
            detected_format=resolved_format,
            ops=ops,
            dropped_count=dropped,
        )
        return io.NodeOutput(output_path, report)


class TransformersToTextEncoderConvert(io.ComfyNode):
    """Convert a Hugging Face Transformers model into a standalone ComfyUI text encoder file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="TransformersToTextEncoderConvert",
            display_name="Transformers to Text Encoder Convert",
            category="ModelUtils/Conversion",
            description=(
                "Convert a Hugging Face Transformers or multimodal language model into a "
                "ComfyUI text encoder file saved in models/text_encoders."
            ),
            is_output_node=True,
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=list_dual_folder_models("transformers", "text_encoders"),
                    tooltip=(
                        "Source safetensors model from models/transformers or models/text_encoders. "
                        "Entries from models/text_encoders are prefixed with text_encoders/."
                    ),
                ),
                io.String.Input(
                    "output_filename",
                    default="converted_text_encoder",
                    multiline=False,
                    tooltip=(
                        "Output filename (with or without .safetensors) saved inside "
                        "models/text_encoders."
                    ),
                ),
                io.Boolean.Input(
                    "keep_vision_weights",
                    default=True,
                    advanced=True,
                    tooltip=(
                        "Keep vision and multimodal projector weights when converting "
                        "vision-language models. Enabled by default so image-aware models "
                        "keep working; turn off to save space if you only need text conditioning."
                    ),
                ),
                io.Boolean.Input(
                    "keep_lm_head",
                    default=True,
                    advanced=True,
                    tooltip=(
                        "Keep the language-model output head weights when converting LLM "
                        "text encoders. Enabled by default so text generation and thinking "
                        "features keep working; turn off to save space for conditioning-only use."
                    ),
                ),
            ],
            outputs=[
                io.AnyType.Output(
                    display_name="output_path",
                    tooltip="Full path to the converted text encoder file in models/text_encoders.",
                ),
                io.String.Output(
                    display_name="conversion_report",
                    tooltip="Summary showing detected format, saved path, and tensor counts.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        output_filename: str,
        keep_vision_weights: bool = True,
        keep_lm_head: bool = True,
    ) -> io.NodeOutput:
        input_path = resolve_dual_folder_model(
            model_name, "transformers", "text_encoders"
        )
        output_path, _ = canonical_model_artifact_path(
            "text_encoders", output_filename
        )

        with MemoryEfficientSafeOpen(input_path, low_memory=True) as handler:
            keys = list(handler.keys())

        resolved_format = detect_text_encoder_format(keys)
        if resolved_format == "hf_gemma4_text_encoder":
            ops, dropped = _plan_hf_gemma4_text_encoder(
                keys,
                keep_vision_weights=keep_vision_weights,
                keep_lm_head=keep_lm_head,
            )
        elif resolved_format == "hf_ovis_2_5_text_encoder":
            ops, dropped = _plan_hf_ovis_2_5_text_encoder(
                keys,
                keep_vision_weights=keep_vision_weights,
                keep_lm_head=keep_lm_head,
            )
        elif resolved_format == "hf_gemma3_vlm_text_encoder":
            ops, dropped = _plan_hf_gemma3_vlm_text_encoder(
                keys,
                keep_vision_weights=keep_vision_weights,
                keep_lm_head=keep_lm_head,
            )
        elif resolved_format == "hf_mistral3_text_encoder":
            ops, dropped = _plan_hf_mistral3_text_encoder(
                keys,
                keep_vision_weights=keep_vision_weights,
                keep_lm_head=keep_lm_head,
            )
        elif resolved_format == "hf_qwen3vl_text_encoder":
            ops, dropped = _plan_hf_qwen3vl_text_encoder(
                keys,
                keep_vision_weights=keep_vision_weights,
                keep_lm_head=keep_lm_head,
            )
        elif resolved_format == "hf_rootless_llm_text_encoder":
            ops, dropped = _plan_hf_rootless_llm_text_encoder(
                keys,
                keep_vision_weights=keep_vision_weights,
                keep_lm_head=keep_lm_head,
            )
        elif resolved_format == "hf_llm_text_encoder":
            ops, dropped = _plan_hf_llm_text_encoder(
                keys,
                keep_vision_weights=keep_vision_weights,
                keep_lm_head=keep_lm_head,
            )
        elif resolved_format == "hf_t5_umt5":
            ops, dropped = _plan_hf_t5_umt5(keys)
        elif resolved_format == "hf_clip":
            ops, dropped = _plan_hf_clip(keys)
        elif resolved_format == "hf_openclip_v2":
            ops, dropped = _plan_hf_openclip_v2(keys)
        else:
            raise ValueError(
                f"Unsupported text encoder format: {resolved_format}"
            )

        report = _execute_streaming_conversion(
            input_path=input_path,
            output_path=output_path,
            model_label=model_name,
            operation_name="TransformersToTextEncoderConvert",
            detected_format=resolved_format,
            ops=ops,
            dropped_count=dropped,
        )
        return io.NodeOutput(output_path, report)


class VAEFormatConvert(io.ComfyNode):
    """Convert a Diffusers or prefixed VAE checkpoint into standalone ComfyUI VAE format."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="VAEFormatConvert",
            display_name="VAE Format Convert",
            category="ModelUtils/Conversion",
            description=(
                "Convert a VAE from Diffusers 2D or 3D layout or prefixed checkpoint keys "
                "into a standalone ComfyUI VAE file saved in models/vae."
            ),
            is_output_node=True,
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=list_dual_folder_models("vae", "diffusers"),
                    tooltip=(
                        "Source safetensors VAE from models/vae or models/diffusers. "
                        "Entries from models/diffusers are prefixed with diffusers/."
                    ),
                ),
                io.String.Input(
                    "output_filename",
                    default="converted_vae",
                    multiline=False,
                    tooltip=(
                        "Output filename (with or without .safetensors) saved inside "
                        "models/vae."
                    ),
                ),
            ],
            outputs=[
                io.AnyType.Output(
                    display_name="output_path",
                    tooltip="Full path to the converted VAE file in models/vae.",
                ),
                io.String.Output(
                    display_name="conversion_report",
                    tooltip="Summary showing detected format, saved path, and tensor counts.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        output_filename: str,
    ) -> io.NodeOutput:
        input_path = resolve_dual_folder_model(model_name, "vae", "diffusers")
        output_path, _ = canonical_model_artifact_path("vae", output_filename)

        with MemoryEfficientSafeOpen(input_path, low_memory=True) as handler:
            keys = list(handler.keys())

        resolved_format = detect_vae_format(keys)
        if resolved_format == "vae_diffusers_2d_to_ldm":
            ops, dropped = _plan_vae_diffusers_2d_to_ldm(keys)
        elif resolved_format == "vae_diffusers_wan3d_to_comfy":
            ops, dropped = _plan_vae_diffusers_wan3d_to_comfy(keys)
        elif resolved_format == "vae_prefix_remap":
            ops, dropped = _plan_vae_prefix_remap(keys)
        elif resolved_format == "vae_passthrough":
            ops, dropped = _plan_passthrough(keys)
        else:
            raise ValueError(f"Unsupported VAE format: {resolved_format}")

        report = _execute_streaming_conversion(
            input_path=input_path,
            output_path=output_path,
            model_label=model_name,
            operation_name="VAEFormatConvert",
            detected_format=resolved_format,
            ops=ops,
            dropped_count=dropped,
        )
        return io.NodeOutput(output_path, report)
