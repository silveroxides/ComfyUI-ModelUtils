import json
import logging
import os
import re
from collections import defaultdict
from typing import Any

import comfy.utils
import numpy as np
import torch
from comfy_api.latest import io

from .artifact_paths import (
    canonical_model_artifact_path,
    list_gguf_models,
    resolve_gguf_model,
)
from .device_utils import (
    cleanup_after_operation,
    estimate_model_size,
    prepare_for_large_operation,
)
from .uel_io import atomic_uel_writer

logger = logging.getLogger(__name__)

GGUF_SEARCH_CATEGORIES: tuple[str, ...] = (
    "unet_gguf",
    "diffusion_models",
    "text_encoders",
    "clip",
    "checkpoints",
    "transformers",
    "llm",
)

_NO_GGUF_PLACEHOLDER = "No .gguf files found"

_OUTPUT_CATEGORIES: tuple[str, ...] = (
    "transformers",
    "diffusers",
    "diffusion_models",
    "text_encoders",
    "checkpoints",
)

_KEY_NAMING_MODES: tuple[str, ...] = (
    "auto_huggingface",
    "preserve_gguf",
)

_DEQUANT_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

# Architectures whose llama.cpp GGUF q_proj/k_proj weights use interleaved RoPE layout
# and must be un-permuted when converting to standard Hugging Face transformers layout.
# Architectures such as qwen2, qwen3, qwen2vl, qwen3vl, gemma*, phi3, and glm4 already
# use non-interleaved RoPE and must never be permuted.
_INTERLEAVED_ROPE_ARCHS: frozenset[str] = frozenset(
    {"llama", "mistral", "falcon", "starcoder", "starcoder2"}
)

_SPLIT_FILENAME_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<part>\d+)-of-(?P<total>\d+)\.gguf$",
    re.IGNORECASE,
)

_LLM_TOP_LEVEL_MAP: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output_norm.bias": "model.norm.bias",
    "output.weight": "lm_head.weight",
    "output.bias": "lm_head.bias",
}

_LLM_BLK_RE = re.compile(r"^blk\.(\d+)\.([a-z0-9_]+)\.(.+)$")
_POST_NORM_RE = re.compile(r"^blk\.\d+\.(?:post_attention_norm|post_ffw_norm)\.")

_MMPROJ_BLK_RE = re.compile(r"^v\.blk\.(\d+)\.([a-z0-9_]+)\.(.+)$")
_MMPROJ_DEEPSTACK_RE = re.compile(r"^v\.deepstack\.(\d+)\.(.+)$")

_QWEN2VL_PROJECTORS: frozenset[str] = frozenset({"qwen2vl_merger", "qwen2.5vl_merger"})
_QWEN3VL_PROJECTORS: frozenset[str] = frozenset({"qwen3vl_merger"})


def _require_gguf():
    """Lazily import the optional 'gguf' package only when conversion executes."""
    try:
        import gguf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The optional 'gguf' package is required to convert GGUF files. "
            "Install it in your ComfyUI Python environment with: pip install gguf"
        ) from exc
    return gguf


def _read_kv(reader: Any, key: str, default: Any = None) -> Any:
    """Read a decoded metadata value from a GGUFReader field."""
    field = reader.fields.get(key)
    if field is None:
        return default
    value = field.contents() if hasattr(field, "contents") else None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _read_kv_int(reader: Any, key: str, default: int | None = None) -> int | None:
    value = _read_kv(reader, key, None)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _read_kv_str(reader: Any, key: str, default: str | None = None) -> str | None:
    value = _read_kv(reader, key, None)
    if value is None:
        return default
    return str(value)


def _extract_gguf_string_list(reader: Any, key: str) -> list[str]:
    """Extract a list of UTF-8 strings from a GGUF array metadata field."""
    field = (
        reader.get_field(key)
        if hasattr(reader, "get_field")
        else reader.fields.get(key)
    )
    if field is None:
        return []

    parts = getattr(field, "parts", None)
    data = getattr(field, "data", None)
    result: list[str] = []
    if parts is not None and data is not None:
        for idx in data:
            part = parts[idx]
            if isinstance(part, str):
                result.append(part)
            elif isinstance(part, (bytes, bytearray, memoryview)):
                result.append(bytes(part).decode("utf-8", errors="replace"))
            elif isinstance(part, np.ndarray):
                result.append(part.tobytes().decode("utf-8", errors="replace"))
            else:
                result.append(str(part))
        return result

    if hasattr(field, "contents"):
        value = field.contents()
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, (bytes, bytearray, memoryview)):
                    result.append(bytes(item).decode("utf-8", errors="replace"))
                else:
                    result.append(str(item))
    return result


def _extract_gguf_numeric_list(reader: Any, key: str) -> list[float]:
    """Extract a list of floats from a GGUF numeric array metadata field."""
    field = (
        reader.get_field(key)
        if hasattr(reader, "get_field")
        else reader.fields.get(key)
    )
    if field is None:
        return []

    parts = getattr(field, "parts", None)
    data = getattr(field, "data", None)
    result: list[float] = []
    if parts is not None and data is not None:
        for idx in data:
            part = parts[idx]
            if isinstance(part, np.ndarray):
                for item in part.flat:
                    result.append(float(item))
            elif isinstance(part, np.generic):
                result.append(float(part.item()))
            else:
                result.append(float(part))
        return result

    if hasattr(field, "contents"):
        value = field.contents()
        if isinstance(value, (list, tuple)):
            for item in value:
                result.append(float(item))
    return result


def _build_tokenizer_json_from_gguf(reader: Any) -> bytes | None:
    """Synthesize a Hugging Face tokenizer.json v1.0 payload from GGUF KV fields."""
    tokens = _extract_gguf_string_list(reader, "tokenizer.ggml.tokens")
    if not tokens:
        return None

    model_type = (_read_kv_str(reader, "tokenizer.ggml.model") or "").lower()
    merges = _extract_gguf_string_list(reader, "tokenizer.ggml.merges")
    scores = _extract_gguf_numeric_list(reader, "tokenizer.ggml.scores")
    token_types = _extract_gguf_numeric_list(reader, "tokenizer.ggml.token_type")
    unk_id = _read_kv_int(reader, "tokenizer.ggml.unknown_token_id", 0)
    if unk_id is None or unk_id < 0 or unk_id >= len(tokens):
        unk_id = 0

    added_tokens: list[dict[str, Any]] = []
    for idx, tok in enumerate(tokens):
        tt = int(token_types[idx]) if idx < len(token_types) else 1
        if tt in (3, 4):
            added_tokens.append(
                {
                    "id": idx,
                    "content": tok,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": (tt == 3),
                }
            )

    if merges or model_type in ("gpt2", "bpe"):
        payload: dict[str, Any] = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added_tokens,
            "normalizer": None,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": True,
            },
            "post_processor": None,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": True,
                "trim_offsets": True,
                "use_regex": True,
            },
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": None,
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": False,
                "vocab": {tok: idx for idx, tok in enumerate(tokens)},
                "merges": merges,
            },
        }
    else:
        payload = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added_tokens,
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "\u2581",
                "prepend_scheme": "always",
            },
            "post_processor": None,
            "decoder": {
                "type": "Metaspace",
                "replacement": "\u2581",
                "prepend_scheme": "always",
            },
            "model": {
                "type": "Unigram",
                "unk_id": unk_id,
                "vocab": [
                    [tok, float(scores[idx]) if idx < len(scores) else 0.0]
                    for idx, tok in enumerate(tokens)
                ],
                "byte_fallback": False,
            },
        }

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _find_gguf_companion_tokenizers(main_path: str) -> dict[str, bytes]:
    """Locate companion tokenizer files adjacent to a GGUF file."""
    stem, _ = os.path.splitext(main_path)
    directory = os.path.dirname(main_path)
    found: dict[str, bytes] = {}
    for fname, tensor_key in (
        ("tokenizer.json", "tokenizer_json"),
        ("tekken.json", "tekken_model"),
        ("tokenizer.model", "spiece_model"),
    ):
        for candidate in (f"{stem}.{fname}", os.path.join(directory, fname)):
            if os.path.isfile(candidate):
                with open(candidate, "rb") as fh:
                    raw = fh.read()
                if raw:
                    found[tensor_key] = raw
                    break
    return found


def _discover_split_parts(gguf_path: str, reader: Any) -> list[str]:
    """Discover all sibling parts of a multi-part GGUF file via split.no / split.count."""
    split_count = _read_kv_int(reader, "split.count")
    if split_count is None or split_count <= 1:
        return [gguf_path]

    directory = os.path.dirname(gguf_path)
    filename = os.path.basename(gguf_path)
    match = _SPLIT_FILENAME_RE.match(filename)
    if match is None:
        raise ValueError(
            f"Multi-part GGUF '{filename}' declares split.count={split_count}, "
            "but its filename does not match '*-NNNNN-of-NNNNN.gguf'."
        )

    prefix = match.group("prefix")
    part_str = match.group("part")
    total_str = match.group("total")
    if int(total_str) != split_count:
        raise ValueError(
            f"Multi-part GGUF '{filename}' declares split.count={split_count}, "
            f"which conflicts with filename total {int(total_str)}."
        )

    width = len(part_str)
    part_paths: list[str] = []
    missing: list[str] = []
    for part_idx in range(1, split_count + 1):
        part_name = f"{prefix}-{part_idx:0{width}d}-of-{split_count:0{width}d}.gguf"
        part_path = os.path.join(directory, part_name)
        if not os.path.isfile(part_path):
            missing.append(part_name)
        else:
            part_paths.append(part_path)

    if missing:
        raise FileNotFoundError(
            f"Missing multi-part GGUF file(s) in '{directory}': {', '.join(missing)}"
        )
    return part_paths


def _extract_gguf_tensor(
    gguf_mod: Any,
    tensor: Any,
    dequant_dtype: torch.dtype,
) -> tuple[torch.Tensor, bool]:
    """Extract a GGUF tensor as a contiguous CPU torch.Tensor.

    Returns (tensor, was_dequantized). Unquantized native types and BF16 are preserved
    losslessly; quantized GGML types are dequantized and cast to dequant_dtype.
    """
    qtype = gguf_mod.GGMLQuantizationType
    native_types = {
        qtype.F32,
        qtype.F16,
        qtype.F64,
        qtype.I8,
        qtype.I16,
        qtype.I32,
        qtype.I64,
    }
    expected_shape = tuple(reversed(tensor.shape.tolist()))

    if tensor.tensor_type in native_types:
        arr = np.array(tensor.data, copy=True)
        out = torch.from_numpy(arr)
        if tuple(out.shape) != expected_shape:
            out = out.reshape(expected_shape)
        return out.contiguous(), False

    if tensor.tensor_type == qtype.BF16:
        raw = np.array(tensor.data, dtype=np.uint8, copy=True)
        out = torch.from_numpy(raw).view(torch.bfloat16).reshape(expected_shape)
        return out.contiguous(), False

    try:
        dequantized = gguf_mod.quants.dequantize(tensor.data, tensor.tensor_type)
    except NotImplementedError as exc:
        raise NotImplementedError(
            f"Unsupported GGUF quantization type '{tensor.tensor_type.name}' "
            f"for tensor '{tensor.name}'."
        ) from exc

    out = torch.from_numpy(np.ascontiguousarray(dequantized)).to(dtype=dequant_dtype)
    if tuple(out.shape) != expected_shape:
        out = out.reshape(expected_shape)
    return out.contiguous(), True


def _unpermute_rope(tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Undo llama.cpp interleaved RoPE head permutation for Q/K projection weights."""
    if n_heads <= 0 or tensor.ndim == 0:
        return tensor
    orig_shape = tensor.shape
    if orig_shape[0] % (n_heads * 2) != 0:
        return tensor
    head_dim = orig_shape[0] // n_heads
    rest = orig_shape[1:]
    return (
        tensor.reshape(n_heads, head_dim // 2, 2, *rest)
        .transpose(1, 2)
        .contiguous()
        .reshape(orig_shape)
    )


def _map_llm_key(src_name: str, has_post_norms: bool) -> str:
    """Map standard llama.cpp LLM GGUF tensor names to Hugging Face transformers keys.

    Non-llama.cpp keys (for example, diffusion GGUF weights) pass through unchanged.
    """
    mapped = _LLM_TOP_LEVEL_MAP.get(src_name)
    if mapped is not None:
        return mapped

    match = _LLM_BLK_RE.match(src_name)
    if match is None:
        return src_name

    layer_idx, sub, param = match.group(1), match.group(2), match.group(3)
    blk_map = {
        "attn_norm": "input_layernorm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
        "ffn_norm": (
            "pre_feedforward_layernorm" if has_post_norms else "post_attention_layernorm"
        ),
        "post_attention_norm": "post_attention_layernorm",
        "post_ffw_norm": "post_feedforward_layernorm",
    }
    hf_sub = blk_map.get(sub)
    if hf_sub is None:
        return src_name
    return f"model.layers.{layer_idx}.{hf_sub}.{param}"


def _map_mmproj_simple_key(src_name: str, projector_type: str) -> str | None:
    """Map a direct 1-to-1 mmproj GGUF tensor name to Hugging Face vision keys.

    Returns None for tensors that require multi-tensor fusion (patch_embd pair or split Q/K/V).
    """
    if src_name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
        return None
    if src_name == "v.patch_embd.bias":
        return "visual.patch_embed.proj.bias"

    is_qwen3 = projector_type in _QWEN3VL_PROJECTORS

    if is_qwen3 and src_name.startswith("v.position_embd."):
        param = src_name[len("v.position_embd.") :]
        return f"visual.pos_embed.{param}"

    if src_name.startswith("v.post_ln."):
        param = src_name[len("v.post_ln.") :]
        return (
            f"visual.merger.norm.{param}"
            if is_qwen3
            else f"visual.merger.ln_q.{param}"
        )

    if src_name.startswith("mm.0."):
        param = src_name[len("mm.0.") :]
        return (
            f"visual.merger.linear_fc1.{param}"
            if is_qwen3
            else f"visual.merger.mlp.0.{param}"
        )

    if src_name.startswith("mm.2."):
        param = src_name[len("mm.2.") :]
        return (
            f"visual.merger.linear_fc2.{param}"
            if is_qwen3
            else f"visual.merger.mlp.2.{param}"
        )

    if is_qwen3:
        ds_match = _MMPROJ_DEEPSTACK_RE.match(src_name)
        if ds_match is not None:
            ds_idx, rest = ds_match.group(1), ds_match.group(2)
            for prefix, target in (
                ("ln.", "norm."),
                ("norm.", "norm."),
                ("post_ln.", "norm."),
                ("fc1.", "linear_fc1."),
                ("mm.0.", "linear_fc1."),
                ("linear_fc1.", "linear_fc1."),
                ("fc2.", "linear_fc2."),
                ("mm.2.", "linear_fc2."),
                ("linear_fc2.", "linear_fc2."),
            ):
                if rest.startswith(prefix):
                    return (
                        f"visual.deepstack_merger_list.{ds_idx}."
                        f"{target}{rest[len(prefix) :]}"
                    )
            return src_name

    blk_match = _MMPROJ_BLK_RE.match(src_name)
    if blk_match is None:
        return src_name

    layer_idx, sub, param = blk_match.group(1), blk_match.group(2), blk_match.group(3)
    if sub in ("attn_q", "attn_k", "attn_v"):
        return None
    if sub == "ln1":
        return f"visual.blocks.{layer_idx}.norm1.{param}"
    if sub == "ln2":
        return f"visual.blocks.{layer_idx}.norm2.{param}"
    if sub == "attn_qkv":
        return f"visual.blocks.{layer_idx}.attn.qkv.{param}"
    if sub == "attn_out":
        return f"visual.blocks.{layer_idx}.attn.proj.{param}"

    if is_qwen3:
        if sub == "ffn_up":
            return f"visual.blocks.{layer_idx}.mlp.linear_fc1.{param}"
        if sub == "ffn_down":
            return f"visual.blocks.{layer_idx}.mlp.linear_fc2.{param}"
    else:
        if sub == "ffn_gate":
            return f"visual.blocks.{layer_idx}.mlp.gate_proj.{param}"
        if sub == "ffn_up":
            return f"visual.blocks.{layer_idx}.mlp.up_proj.{param}"
        if sub == "ffn_down":
            return f"visual.blocks.{layer_idx}.mlp.down_proj.{param}"

    return src_name


def _write_mmproj_tensors(
    gguf_mod: Any,
    mmproj_reader: Any,
    writer: Any,
    key_naming: str,
    dequant_dtype: torch.dtype,
    pbar: Any,
) -> tuple[int, int, str | None]:
    """Stream mmproj GGUF tensors into an open UEL writer.

    Returns (written_count, dequantized_count, projector_type).
    """
    projector_type = _read_kv_str(mmproj_reader, "clip.projector_type")
    if key_naming == "auto_huggingface":
        if projector_type not in (_QWEN2VL_PROJECTORS | _QWEN3VL_PROJECTORS):
            raise ValueError(
                f"Unsupported mmproj clip.projector_type '{projector_type}' for "
                "automatic Hugging Face key mapping. Use key_naming='preserve_gguf' "
                "to convert this projector without renaming."
            )

    written = 0
    dequantized = 0

    if key_naming == "preserve_gguf":
        for tensor in mmproj_reader.tensors:
            data, was_deq = _extract_gguf_tensor(gguf_mod, tensor, dequant_dtype)
            writer.write(tensor.name, data.cpu().contiguous())
            del data
            written += 1
            dequantized += int(was_deq)
            pbar.update(1)
        return written, dequantized, projector_type

    patch_pair: dict[str, torch.Tensor] = {}
    qkv_groups: dict[tuple[str, str], dict[str, torch.Tensor]] = defaultdict(dict)

    for tensor in mmproj_reader.tensors:
        src_name = tensor.name
        data, was_deq = _extract_gguf_tensor(gguf_mod, tensor, dequant_dtype)
        dequantized += int(was_deq)

        if src_name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
            patch_pair[src_name] = data
            pbar.update(1)
            continue

        blk_match = _MMPROJ_BLK_RE.match(src_name)
        if blk_match is not None and blk_match.group(2) in (
            "attn_q",
            "attn_k",
            "attn_v",
        ):
            layer_idx, sub, param = (
                blk_match.group(1),
                blk_match.group(2),
                blk_match.group(3),
            )
            group = qkv_groups[(layer_idx, param)]
            group[sub] = data
            if len(group) == 3:
                fused = torch.cat(
                    (group["attn_q"], group["attn_k"], group["attn_v"]), dim=0
                )
                dst_key = f"visual.blocks.{layer_idx}.attn.qkv.{param}"
                writer.write(dst_key, fused.cpu().contiguous())
                del fused
                group.clear()
                del qkv_groups[(layer_idx, param)]
                written += 1
            pbar.update(1)
            continue

        dst_key = _map_mmproj_simple_key(src_name, projector_type or "")
        if dst_key is None:
            dst_key = src_name
        writer.write(dst_key, data.cpu().contiguous())
        del data
        written += 1
        pbar.update(1)

    if patch_pair:
        w0 = patch_pair.pop("v.patch_embd.weight", None)
        w1 = patch_pair.pop("v.patch_embd.weight.1", None)
        if w0 is not None and w1 is not None:
            if w0.ndim == 4 and w1.ndim == 4:
                proj_weight = torch.stack((w0, w1), dim=2)
            else:
                proj_weight = torch.cat((w0, w1), dim=2)
            writer.write("visual.patch_embed.proj.weight", proj_weight.cpu().contiguous())
            del proj_weight
            written += 1
        elif w0 is not None:
            proj_weight = w0.unsqueeze(2) if w0.ndim == 4 else w0
            writer.write("visual.patch_embed.proj.weight", proj_weight.cpu().contiguous())
            del proj_weight
            written += 1
        elif w1 is not None:
            writer.write("visual.patch_embed.proj.weight.1", w1.cpu().contiguous())
            written += 1
        del w0, w1

    for (layer_idx, param), group in list(qkv_groups.items()):
        for sub, data in group.items():
            writer.write(
                f"visual.blocks.{layer_idx}.{sub}.{param}",
                data.cpu().contiguous(),
            )
            written += 1
        group.clear()

    return written, dequantized, projector_type


class GGUFToSafetensorsConvert(io.ComfyNode):
    """Convert a GGUF model (and optional companion vision projector) to safetensors."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        gguf_files = list_gguf_models(GGUF_SEARCH_CATEGORIES)
        gguf_options = gguf_files if gguf_files else [_NO_GGUF_PLACEHOLDER]
        mmproj_options = ["None", *gguf_files]

        return io.Schema(
            node_id="GGUFToSafetensorsConvert",
            display_name="GGUF to Safetensors Convert",
            category="ModelUtils/Conversion",
            description=(
                "Convert a GGUF model file into a standard safetensors checkpoint "
                "using streaming writes. Supports multi-part split GGUF sets, "
                "automatic Hugging Face weight naming, and optional companion "
                "vision projector merging."
            ),
            inputs=[
                io.Combo.Input(
                    "gguf_model",
                    options=gguf_options,
                    tooltip=(
                        "Main GGUF model file to convert. Automatically detects "
                        "sibling parts when you select any file in a multi-part GGUF set."
                    ),
                ),
                io.Combo.Input(
                    "output_category",
                    options=list(_OUTPUT_CATEGORIES),
                    default="transformers",
                    tooltip=(
                        "ComfyUI models subfolder where the converted safetensors "
                        "file will be saved. Use 'transformers' for language and "
                        "vision-language models."
                    ),
                ),
                io.String.Input(
                    "output_filename",
                    default="converted_from_gguf",
                    tooltip=(
                        "Output filename inside the chosen model folder. "
                        "The .safetensors extension is added automatically if omitted."
                    ),
                ),
                io.Combo.Input(
                    "mmproj_gguf",
                    options=mmproj_options,
                    default="None",
                    tooltip=(
                        "Optional companion vision projector GGUF file to merge "
                        "into the same safetensors output. Leave on 'None' for "
                        "text-only or diffusion models."
                    ),
                ),
                io.Combo.Input(
                    "key_naming",
                    options=list(_KEY_NAMING_MODES),
                    default="auto_huggingface",
                    tooltip=(
                        "How to name weights in the output file. 'auto_huggingface' "
                        "converts standard language and vision-language names for "
                        "Hugging Face loaders; 'preserve_gguf' keeps original GGUF names."
                    ),
                ),
                io.Combo.Input(
                    "dequant_dtype",
                    options=list(_DEQUANT_DTYPES.keys()),
                    default="bf16",
                    advanced=True,
                    tooltip=(
                        "Precision used when unpacking quantized GGUF weights. "
                        "Unquantized weights such as BF16, FP16, and FP32 are "
                        "always copied without changing their precision."
                    ),
                ),
            ],
            outputs=[
                io.AnyType.Output(
                    "output_path",
                    display_name="output_path",
                    tooltip=(
                        "Relative path to the saved safetensors file inside the "
                        "selected model folder, ready to connect to model loaders."
                    ),
                ),
                io.String.Output(
                    "conversion_report",
                    display_name="conversion_report",
                    tooltip=(
                        "Summary of the conversion, including source files, "
                        "detected architecture, tensor counts, and saved path."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        gguf_model: str,
        output_category: str = "transformers",
        output_filename: str = "converted_from_gguf",
        mmproj_gguf: str = "None",
        key_naming: str = "auto_huggingface",
        dequant_dtype: str = "bf16",
    ) -> io.NodeOutput:
        if gguf_model == _NO_GGUF_PLACEHOLDER:
            raise ValueError(
                "No .gguf files were found in your ComfyUI model folders. "
                "Place a .gguf file in a model folder and refresh the node."
            )
        if key_naming not in _KEY_NAMING_MODES:
            raise ValueError(f"Unsupported key_naming mode: {key_naming}")
        if dequant_dtype not in _DEQUANT_DTYPES:
            raise ValueError(f"Unsupported dequant_dtype: {dequant_dtype}")

        gguf_mod = _require_gguf()
        target_dequant_dtype = _DEQUANT_DTYPES[dequant_dtype]

        main_path = resolve_gguf_model(gguf_model, GGUF_SEARCH_CATEGORIES)
        mmproj_path = (
            resolve_gguf_model(mmproj_gguf, GGUF_SEARCH_CATEGORIES)
            if mmproj_gguf and mmproj_gguf != "None"
            else None
        )
        output_path, loader_value = canonical_model_artifact_path(
            output_category, output_filename
        )

        primary_reader = gguf_mod.GGUFReader(main_path)
        part_paths = _discover_split_parts(main_path, primary_reader)
        readers = [
            primary_reader if os.path.normcase(os.path.realpath(p)) == os.path.normcase(os.path.realpath(main_path))
            else gguf_mod.GGUFReader(p)
            for p in part_paths
        ]
        mmproj_reader = gguf_mod.GGUFReader(mmproj_path) if mmproj_path else None

        arch = (_read_kv_str(readers[0], "general.architecture") or "").lower()
        n_heads = _read_kv_int(readers[0], f"{arch}.attention.head_count") if arch else None
        n_kv_heads = (
            _read_kv_int(readers[0], f"{arch}.attention.head_count_kv", n_heads)
            if arch
            else None
        )
        apply_rope_unpermute = (
            key_naming == "auto_huggingface"
            and arch in _INTERLEAVED_ROPE_ARCHS
            and n_heads is not None
        )

        has_post_norms = any(
            _POST_NORM_RE.match(t.name) is not None
            for r in readers
            for t in r.tensors
        )

        total_tensors = sum(len(r.tensors) for r in readers)
        if mmproj_reader is not None:
            total_tensors += len(mmproj_reader.tensors)

        estimated_gb = sum(estimate_model_size(p) for p in part_paths)
        if mmproj_path is not None:
            estimated_gb += estimate_model_size(mmproj_path)
        prepare_for_large_operation(estimated_gb)

        pbar = comfy.utils.ProgressBar(max(total_tensors, 1))
        written_main = 0
        dequantized_main = 0
        rope_unpermuted = 0
        written_mmproj = 0
        dequantized_mmproj = 0
        projector_type: str | None = None
        embedded_tokenizers: list[str] = []
        written_keys: set[str] = set()

        metadata: dict[str, str] = {
            "format": "pt",
            "modelutils_source_format": "gguf",
            "modelutils_key_naming": key_naming,
        }
        if arch:
            metadata["modelutils_gguf_architecture"] = arch

        try:
            with atomic_uel_writer(output_path, metadata=metadata) as writer:
                for reader in readers:
                    for tensor in reader.tensors:
                        src_name = tensor.name
                        data, was_deq = _extract_gguf_tensor(
                            gguf_mod, tensor, target_dequant_dtype
                        )
                        dequantized_main += int(was_deq)

                        if apply_rope_unpermute:
                            blk_match = _LLM_BLK_RE.match(src_name)
                            if blk_match is not None:
                                sub = blk_match.group(2)
                                if sub == "attn_q" and n_heads is not None:
                                    data = _unpermute_rope(data, n_heads)
                                    rope_unpermuted += 1
                                elif sub == "attn_k" and n_kv_heads is not None:
                                    data = _unpermute_rope(data, n_kv_heads)
                                    rope_unpermuted += 1

                        dst_key = (
                            _map_llm_key(src_name, has_post_norms)
                            if key_naming == "auto_huggingface"
                            else src_name
                        )
                        writer.write(dst_key, data.cpu().contiguous())
                        written_keys.add(dst_key)
                        del data
                        written_main += 1
                        pbar.update(1)

                if mmproj_reader is not None:
                    (
                        written_mmproj,
                        dequantized_mmproj,
                        projector_type,
                    ) = _write_mmproj_tensors(
                        gguf_mod,
                        mmproj_reader,
                        writer,
                        key_naming,
                        target_dequant_dtype,
                        pbar,
                    )

                companion_tokenizers = _find_gguf_companion_tokenizers(main_path)
                for tensor_key, raw in companion_tokenizers.items():
                    if tensor_key in written_keys:
                        continue
                    writer.write(
                        tensor_key,
                        torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                        .cpu()
                        .contiguous(),
                    )
                    written_keys.add(tensor_key)
                    embedded_tokenizers.append(tensor_key)

                if "tokenizer_json" not in written_keys:
                    synthesized_tok = _build_tokenizer_json_from_gguf(readers[0])
                    if synthesized_tok is not None:
                        writer.write(
                            "tokenizer_json",
                            torch.frombuffer(
                                bytearray(synthesized_tok), dtype=torch.uint8
                            )
                            .cpu()
                            .contiguous(),
                        )
                        written_keys.add("tokenizer_json")
                        embedded_tokenizers.append("tokenizer_json")
        finally:
            readers.clear()
            mmproj_reader = None
            cleanup_after_operation()

        report_lines = [
            f"Saved: {output_path}",
            f"Loader path: {loader_value}",
            f"Architecture: {arch or 'unknown'}",
            f"Key naming: {key_naming}",
            f"Source parts: {len(part_paths)}",
            f"Main tensors written: {written_main} (dequantized: {dequantized_main}, RoPE un-permuted: {rope_unpermuted})",
        ]
        if mmproj_path is not None:
            report_lines.append(
                f"Vision projector ({projector_type or 'unknown'}) tensors written: "
                f"{written_mmproj} (dequantized: {dequantized_mmproj})"
            )
        if embedded_tokenizers:
            report_lines.append(
                f"Embedded tokenizers: {', '.join(embedded_tokenizers)}"
            )

        report = "\n".join(report_lines)
        logger.info("GGUFToSafetensorsConvert completed: %s", output_path)
        return io.NodeOutput(loader_value, report)
