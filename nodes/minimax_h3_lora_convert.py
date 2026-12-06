from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re

import comfy.utils
from comfy_api.latest import io
import folder_paths
import torch
from unifiedefficientloader import MemoryEfficientSafeOpen

from .artifact_paths import canonical_model_artifact_path
from .device_utils import cleanup_after_operation
from .minimax_h3_fold import _detect_time_embedder_keys, _fold_curve_basis
from .quantization_guard import _is_low_bit, inspect_low_bit_input
from .uel_io import atomic_uel_writer

_FACTOR_RE = re.compile(
    r"^(?P<module>.+)\.(?:lora_(?P<factor_ab>[AB])|lora[._](?P<factor_word>down|up))(?:\.default)?(?:\.weight)?$"
)
_BLOCK_RE = re.compile(r"^transformer_blocks\.(?P<index>\d+)\.(?P<tail>.+)$")
_REFINER_RE = re.compile(r"^token_refiner\.refiner_blocks\.(?P<index>\d+)\.(?P<tail>.+)$")
_QKV_RE = re.compile(r"^attn\.to_(?P<part>[qkv])$")

_DIRECT_TAILS = {
    "attn.to_out.0": "attn.out_proj",
    "ff.net.0.proj": "mlp.fc1",
    "ff.net.2": "mlp.fc2",
    "norm1": "norm1",
    "norm2": "norm2",
    "attn.norm_q": "attn.q_norm",
    "attn.norm_k": "attn.k_norm",
    "adaln_proj.linear": "adaln_proj.linear",
}

_EXTRA_PREFIX_MAP = {
    "context_embedder": "condition_proj",
    "proj_in": "video_patch_proj",
    "proj_out": "final_layer.video_out",
    "audio_proj_in": "audio_patch_proj",
    "audio_proj_out": "final_layer.audio_out",
    "norm_out.norm": "final_layer.norm",
    "norm_out.linear": "final_layer.adaln_proj.linear",
    "time_embedder.linear_1": "time_embedder.proj_in",
    "time_embedder.linear_2": "time_embedder.proj_out",
    "token_refiner.final_norm": "token_refiner.final_norm",
}

_EXACT_FULL_KEY_MAP = {
    "norm_out.folded_bias": "diffusion_model.final_layer.adaln_proj.linear.bias",
    "time_embedder.table": "diffusion_model.adaln_t_table",
}


@dataclass(frozen=True)
class _ConversionUnit:
    target: str
    sources: tuple[str, ...]
    qkv: bool
    qkv_parts: tuple[str, ...] = ()
    is_swiglu: bool = False
    set_weight: bool = False
    ref_weight_key: str | None = None
    bias_source: str | None = None


def _strip_diffusers_wrappers(name: str) -> str:
    return name.removeprefix("base_model.model.").removeprefix("transformer.")


def _reject_dwd_key(clean_name: str, raw_key: str) -> None:
    if clean_name.startswith("dwd_"):
        raise ValueError(
            f"Unsupported MiniMax H3 DWD adapter key '{raw_key}'; DWD pixel-head modules require ComfyUI-piFlow and cannot be loaded natively as a LoRA."
        )


def _target_module(module: str) -> tuple[str, str | None, bool]:
    """Map Diffusers module name to ComfyUI native target module.

    Returns:
        (target_module, qkv_part, is_swiglu_fc1)
    """
    clean_mod = _strip_diffusers_wrappers(module)
    _reject_dwd_key(clean_mod, module)
    match = _BLOCK_RE.fullmatch(clean_mod)
    if match:
        prefix = f"diffusion_model.blocks.{match.group('index')}"
        tail = match.group("tail")
    else:
        match = _REFINER_RE.fullmatch(clean_mod)
        if match:
            prefix = f"diffusion_model.token_refiner.blocks.{match.group('index')}"
            tail = match.group("tail")
        else:
            for old_pfx, new_pfx in _EXTRA_PREFIX_MAP.items():
                if clean_mod == old_pfx or clean_mod.startswith(f"{old_pfx}."):
                    target = f"diffusion_model.{new_pfx}{clean_mod[len(old_pfx):]}"
                    return target, None, False
            raise ValueError(f"Unsupported MiniMax H3 Diffusers module: {module}")

    qkv = _QKV_RE.fullmatch(tail)
    if qkv:
        return f"{prefix}.attn.qkv_proj", qkv.group("part"), False

    if tail in _DIRECT_TAILS:
        target = f"{prefix}.{_DIRECT_TAILS[tail]}"
        is_swiglu = (tail == "ff.net.0.proj")
        return target, None, is_swiglu

    raise ValueError(f"Unsupported MiniMax H3 Diffusers module tail: {module}")


def _target_full_key(key: str) -> tuple[str, str | None, bool, str | None]:
    """Map a non-LoRA Diffusers tensor key to its ComfyUI .set_weight output key.

    Returns:
        (output_key, qkv_part, is_swiglu_fc1, weight_module_target)
    """
    clean_key = _strip_diffusers_wrappers(key)
    _reject_dwd_key(clean_key, key)

    if clean_key in _EXACT_FULL_KEY_MAP:
        return f"{_EXACT_FULL_KEY_MAP[clean_key]}.set_weight", None, False, None

    block_match = _BLOCK_RE.fullmatch(clean_key)
    if block_match and block_match.group("tail") == "adaln_proj.folded_bias":
        idx = block_match.group("index")
        return f"diffusion_model.blocks.{idx}.adaln_proj.linear.bias.set_weight", None, False, None

    if clean_key.endswith(".weight"):
        mod = clean_key[:-len(".weight")]
        target_mod, qkv_part, is_swiglu = _target_module(mod)
        return f"{target_mod}.set_weight", qkv_part, is_swiglu, target_mod

    if clean_key.endswith(".bias"):
        mod = clean_key[:-len(".bias")]
        target_mod, qkv_part, _ = _target_module(mod)
        if qkv_part is not None:
            raise ValueError(
                f"Unsupported MiniMax H3 Diffusers bias on bias-free QKV module: {key}"
            )
        return f"{target_mod}.bias.set_weight", None, False, None

    raise ValueError(
        f"Input is not a compatible MiniMax H3 Diffusers PEFT LoRA; unsupported key: {key}"
    )


def _build_plan(keys: list[str]) -> list[_ConversionUnit]:
    """Build conversion work units from input keys."""
    factors: dict[str, dict[str, str]] = {}
    full_keys: list[str] = []
    for key in keys:
        match = _FACTOR_RE.fullmatch(key)
        if not match:
            full_keys.append(key)
            continue
        mod = match.group("module")
        factor = match.group("factor_ab") or (
            "A" if match.group("factor_word") == "down" else "B"
        )
        pair = factors.setdefault(mod, {})
        if factor in pair:
            raise ValueError(f"Duplicate LoRA factor for: {mod}")
        pair[factor] = key

    missing = [mod for mod, pair in factors.items() if set(pair.keys()) != {"A", "B"}]
    if missing:
        raise ValueError(f"Incomplete LoRA A/B pair for: {missing[0]}")

    direct_units: list[_ConversionUnit] = []
    qkv_groups: dict[str, dict[str, tuple[str, str]]] = {}
    weight_targets: set[str] = set()

    for mod, pair in factors.items():
        target, qkv_part, is_swiglu = _target_module(mod)
        source_pair = (pair["A"], pair["B"])
        if qkv_part is None:
            if target in weight_targets:
                raise ValueError(f"Conflicting LoRA targets for: {target}")
            weight_targets.add(target)
            direct_units.append(
                _ConversionUnit(
                    target=target,
                    sources=source_pair,
                    qkv=False,
                    is_swiglu=is_swiglu,
                )
            )
        else:
            qkv_groups.setdefault(target, {})[qkv_part] = source_pair

    qkv_units: list[_ConversionUnit] = []
    for target, parts in qkv_groups.items():
        if target in weight_targets:
            raise ValueError(f"Conflicting LoRA targets for: {target}")
        weight_targets.add(target)
        present_parts = tuple(part for part in ("q", "k", "v") if part in parts)
        sources = tuple(k for part in present_parts for k in parts[part])
        qkv_units.append(
            _ConversionUnit(
                target=target,
                sources=sources,
                qkv=True,
                qkv_parts=present_parts,
            )
        )

    full_qkv_groups: dict[str, dict[str, str]] = {}
    for key in full_keys:
        out_key, qkv_part, is_swiglu, weight_target = _target_full_key(key)
        if qkv_part is None:
            if weight_target is not None:
                if weight_target in weight_targets:
                    raise ValueError(
                        f"Conflicting LoRA and full-weight tensors for: {weight_target}"
                    )
                weight_targets.add(weight_target)
            direct_units.append(
                _ConversionUnit(
                    target=out_key,
                    sources=(key,),
                    qkv=False,
                    is_swiglu=is_swiglu,
                    set_weight=True,
                )
            )
        else:
            full_qkv_groups.setdefault(out_key, {})[qkv_part] = key

    for out_key, parts in full_qkv_groups.items():
        if set(parts.keys()) != {"q", "k", "v"}:
            raise ValueError(f"Incomplete Q/K/V full weight group for: {out_key}")
        weight_target = out_key[:-len(".set_weight")]
        if weight_target in weight_targets:
            raise ValueError(
                f"Conflicting LoRA and full-weight tensors for: {weight_target}"
            )
        weight_targets.add(weight_target)
        sources = tuple(parts[part] for part in ("q", "k", "v"))
        qkv_units.append(
            _ConversionUnit(
                target=out_key,
                sources=sources,
                qkv=True,
                set_weight=True,
            )
        )

    units = sorted(direct_units + qkv_units, key=lambda u: u.target)
    output_keys: list[str] = []
    for unit in units:
        if unit.set_weight:
            output_keys.append(unit.target)
        else:
            output_keys.append(f"{unit.target}.lora_A.weight")
            output_keys.append(f"{unit.target}.lora_B.weight")
    if len(output_keys) != len(set(output_keys)):
        raise ValueError("Conversion would produce duplicate ComfyUI module keys")

    return units


def _validate_pair(down: torch.Tensor, up: torch.Tensor, label: str) -> None:
    if down.ndim != 2 or up.ndim != 2:
        raise ValueError(f"LoRA factors for '{label}' must be 2D matrices")
    if down.shape[0] != up.shape[1]:
        raise ValueError(
            f"LoRA factor rank mismatch for '{label}': down={list(down.shape)}, up={list(up.shape)}"
        )


def _convert_qkv(
    tensors: dict[str, torch.Tensor],
    sources: tuple[str, ...],
    qkv_parts: tuple[str, ...] = ("q", "k", "v"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Q, K, V LoRA factors into block-diagonal qkv_proj factors, zero-padding missing parts."""
    if not qkv_parts or len(sources) != 2 * len(qkv_parts):
        raise ValueError(
            f"Invalid Q/K/V LoRA unit mapping: parts={qkv_parts}, sources={len(sources)}"
        )

    part_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for idx, part in enumerate(qkv_parts):
        down = tensors[sources[2 * idx]]
        up = tensors[sources[2 * idx + 1]]
        _validate_pair(down, up, part.upper())
        part_pairs[part] = (down, up)

    present = [part_pairs[part] for part in qkv_parts]
    if len({down.shape[1] for down, _ in present}) != 1:
        raise ValueError("Q/K/V LoRA input dimensions do not match")
    if len({t.dtype for pair in present for t in pair}) != 1:
        raise ValueError("Q/K/V LoRA dtypes do not match")

    present_out_dims = {up.shape[0] for _, up in present}
    if len(part_pairs) < 3:
        if len(present_out_dims) != 1:
            raise ValueError(
                "Cannot infer missing Q/K/V LoRA output dimension when present parts have different output dimensions"
            )
        inferred_out_dim = next(iter(present_out_dims))
    else:
        inferred_out_dim = 0

    part_out_dims = {
        part: (part_pairs[part][1].shape[0] if part in part_pairs else inferred_out_dim)
        for part in ("q", "k", "v")
    }

    source_dtype = present[0][0].dtype
    source_device = present[0][1].device
    total_rank = sum(down.shape[0] for down, _ in present)
    total_out = sum(part_out_dims[part] for part in ("q", "k", "v"))

    # Concatenate present down matrices vertically: [total_rank, in_dim]
    exact_down = torch.cat([down for down, _ in present], dim=0).contiguous()

    # Place present up matrices block-diagonally; missing Q/K/V slices remain zeros.
    exact_up = torch.zeros(
        (total_out, total_rank),
        dtype=source_dtype,
        device=source_device,
    )
    row = 0
    col = 0
    for part in ("q", "k", "v"):
        out_dim = part_out_dims[part]
        if part in part_pairs:
            part_down, part_up = part_pairs[part]
            part_rank = part_down.shape[0]
            exact_up[row : row + out_dim, col : col + part_rank].copy_(part_up)
            col += part_rank
        row += out_dim

    return exact_down, exact_up.contiguous()


def _swap_swiglu_rows(tensor: torch.Tensor, label: str) -> torch.Tensor:
    """Swap SwiGLU output rows from Diffusers [value; gate] to ComfyUI [gate; value]."""
    if tensor.ndim != 2:
        raise ValueError(f"SwiGLU tensor for '{label}' must be a 2D matrix")
    if tensor.shape[0] % 2 != 0:
        raise ValueError(
            f"SwiGLU tensor for '{label}' has odd output dimension {tensor.shape[0]}"
        )
    val_half, gate_half = tensor.chunk(2, dim=0)
    return torch.cat([gate_half, val_half], dim=0).contiguous()


def _convert_swiglu(
    down: torch.Tensor, up: torch.Tensor, label: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap SwiGLU output halves from Diffusers [value; gate] to ComfyUI [gate; value]."""
    _validate_pair(down, up, label)
    return down.contiguous(), _swap_swiglu_rows(up, label)


def _convert_qkv_full_weight(
    tensors: dict[str, torch.Tensor],
    sources: tuple[str, ...],
) -> torch.Tensor:
    """Concatenate separate Q, K, V full Linear weights into qkv_proj."""
    weights = [tensors[k] for k in sources]
    for part, w in zip(("Q", "K", "V"), weights):
        if w.ndim != 2:
            raise ValueError(f"Full weight for '{part}' must be a 2D matrix")
    if len({w.shape[1] for w in weights}) != 1:
        raise ValueError("Q/K/V full weight input dimensions do not match")
    if len({w.dtype for w in weights}) != 1:
        raise ValueError("Q/K/V full weight dtypes do not match")
    return torch.cat(weights, dim=0).contiguous()


def _is_adaln_set_weight_unit(unit: _ConversionUnit) -> bool:
    return unit.set_weight and unit.target.endswith(".adaln_proj.linear.set_weight")


def _is_adaln_bias_set_weight_unit(unit: _ConversionUnit) -> bool:
    return unit.set_weight and unit.target.endswith(".adaln_proj.linear.bias.set_weight")


def _detect_adaln_table_key(all_keys: list[str]) -> tuple[str, str]:
    for prefix in ("", "diffusion_model.", "model.diffusion_model."):
        table_key = f"{prefix}adaln_t_table"
        if table_key in all_keys:
            return prefix, table_key
    raise KeyError("Reference base model is missing adaln_t_table.")


def _fold_centered_curve_basis(
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    grid_size: int,
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute centered affine subspace (mean[dim], basis[rank, dim]) of silu(time_embedder(t))."""
    _, basis, mean, _ = _fold_curve_basis(
        w1, b1, w2, b2, grid_size, rank, device, centered=True
    )
    assert mean is not None
    return mean, basis.T.contiguous()


def _compute_folded_table_transform(
    table: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean_fold[rank] and centered SVD basis vh[rank, rank] from adaln_t_table."""
    if table.ndim != 2:
        raise ValueError(f"Reference adaln_t_table has shape {tuple(table.shape)}, expected 2D")

    def _compute(calc_device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        table_dev = table.to(calc_device, torch.float32)
        mean_fold = table_dev.mean(dim=0)
        _, _, vh = torch.linalg.svd(table_dev - mean_fold, full_matrices=False)
        return mean_fold.cpu().contiguous(), vh.cpu().contiguous()

    try:
        return _compute(device)
    except (torch.cuda.OutOfMemoryError, RuntimeError):
        if device.type == "cpu":
            raise
        cleanup_after_operation()
        return _compute(torch.device("cpu"))


def _prepare_adaln_unfolding(
    handler: MemoryEfficientSafeOpen,
    units: list[_ConversionUnit],
    reference_model_path: str | None,
    device: torch.device,
) -> tuple[list[_ConversionUnit], MemoryEfficientSafeOpen | None, torch.Tensor | None, torch.Tensor | None, str]:
    """Plan AdaLN adaptation for either an unpruned (time_embedder) or folded (adaln_t_table) base."""
    if not reference_model_path:
        return units, None, None, None, "none"

    adaln_indices = [idx for idx, unit in enumerate(units) if _is_adaln_set_weight_unit(unit)]
    bias_idx_by_target = {
        unit.target[: -len(".bias.set_weight")]: idx
        for idx, unit in enumerate(units)
        if _is_adaln_bias_set_weight_unit(unit)
    }
    if not adaln_indices and not bias_idx_by_target:
        return units, None, None, None, "none"

    ref_handler = MemoryEfficientSafeOpen(reference_model_path, low_memory=True)
    try:
        ref_keys = list(ref_handler.keys())
        ref_key_set = set(ref_keys)
        ref_meta = ref_handler.metadata() or {}
        quant_layers: set[str] = set()
        raw_quant_meta = ref_meta.get("_quantization_metadata")
        if raw_quant_meta:
            try:
                parsed_quant = json.loads(raw_quant_meta)
                if isinstance(parsed_quant, dict) and isinstance(parsed_quant.get("layers"), dict):
                    quant_layers = {str(k) for k in parsed_quant["layers"].keys()}
            except (TypeError, ValueError):
                pass

        def _ensure_unquantized_ref_tensor(key: str, role: str) -> None:
            stem = key[: -len(".weight")] if key.endswith(".weight") else key
            ref_dtype = ref_handler.get_dtype(key)
            if (
                f"{stem}.comfy_quant" in ref_key_set
                or f"{stem}.weight_scale" in ref_key_set
                or f"{stem}.scaled_fp8" in ref_key_set
                or stem in quant_layers
                or key in quant_layers
                or _is_low_bit(ref_handler, key)
                or not ref_dtype.is_floating_point
            ):
                raise ValueError(
                    f"Reference base model {role} '{key}' is quantized ({ref_dtype}); select a reference model with unquantized time_embedder/AdaLN weights."
                )

        ref_mode = "unfolded"
        table_key: str | None = None
        time_keys: dict[str, str] = {}
        try:
            ref_prefix, time_keys = _detect_time_embedder_keys(ref_keys)
        except KeyError:
            try:
                ref_prefix, table_key = _detect_adaln_table_key(ref_keys)
                ref_mode = "folded"
            except KeyError as exc:
                raise ValueError(
                    "Reference base model is missing both time_embedder and adaln_t_table tensors; select an unpruned or folded MiniMax H3 base model."
                ) from exc

        if ref_mode == "unfolded":
            for tkey in time_keys.values():
                _ensure_unquantized_ref_tensor(tkey, "time_embedder tensor")
            target_width = ref_handler.get_shape(time_keys["w2"])[0]
        else:
            assert table_key is not None
            _ensure_unquantized_ref_tensor(table_key, "adaln_t_table")
            table_shape = ref_handler.get_shape(table_key)
            if len(table_shape) != 2:
                raise ValueError(
                    f"Reference adaln_t_table has shape {tuple(table_shape)}, expected 2D"
                )
            target_width = table_shape[1]

        consumed_bias_indices: set[int] = set()
        folded_ranks: set[int] = set()
        updated_units = list(units)

        def _validate_ref_weight(weight_target: str) -> str:
            ref_weight_key = f"{ref_prefix}{weight_target.removeprefix('diffusion_model.')}.weight"
            if ref_weight_key not in ref_key_set:
                raise ValueError(
                    f"Reference base model is missing AdaLN weight '{ref_weight_key}'"
                )
            _ensure_unquantized_ref_tensor(ref_weight_key, "AdaLN weight")
            return ref_weight_key

        for idx in adaln_indices:
            unit = units[idx]
            src_shape = tuple(handler.get_shape(unit.sources[0]))
            if len(src_shape) != 2:
                raise ValueError(
                    f"AdaLN weight '{unit.sources[0]}' has shape {src_shape}, expected a 2D matrix"
                )
            if ref_mode == "unfolded":
                if src_shape[1] == target_width:
                    continue
                if src_shape[1] > target_width:
                    raise ValueError(
                        f"AdaLN weight '{unit.sources[0]}' width {src_shape[1]} exceeds reference time_embedder width {target_width}"
                    )
            elif src_shape[1] != target_width:
                raise ValueError(
                    f"AdaLN weight '{unit.sources[0]}' width {src_shape[1]} does not match folded reference rank {target_width}"
                )

            folded_ranks.add(src_shape[1])
            weight_target = unit.target[: -len(".set_weight")]
            ref_weight_key = _validate_ref_weight(weight_target)

            bias_source = None
            sources = unit.sources
            if weight_target in bias_idx_by_target:
                bias_idx = bias_idx_by_target[weight_target]
                bias_source = units[bias_idx].sources[0]
                sources = (unit.sources[0], bias_source)
                consumed_bias_indices.add(bias_idx)

            updated_units[idx] = _ConversionUnit(
                target=weight_target,
                sources=sources,
                qkv=False,
                is_swiglu=False,
                set_weight=ref_mode == "folded",
                ref_weight_key=ref_weight_key,
                bias_source=bias_source,
            )

        if not folded_ranks and not bias_idx_by_target:
            ref_handler.__exit__(None, None, None)
            return updated_units, None, None, None, "none"

        if ref_mode == "unfolded" and not folded_ranks:
            ref_handler.__exit__(None, None, None)
            return updated_units, None, None, None, "none"

        if len(folded_ranks) > 1:
            raise ValueError(
                f"Inconsistent folded AdaLN ranks in adapter: {sorted(folded_ranks)}"
            )
        curve_rank = next(iter(folded_ranks)) if folded_ranks else target_width

        # Standalone AdaLN bias units in an adapter
        for weight_target, bias_idx in bias_idx_by_target.items():
            if bias_idx in consumed_bias_indices:
                continue
            bias_unit = units[bias_idx]
            ref_weight_key = _validate_ref_weight(weight_target)
            updated_units[bias_idx] = _ConversionUnit(
                target=weight_target,
                sources=bias_unit.sources,
                qkv=False,
                is_swiglu=False,
                set_weight=ref_mode == "folded",
                ref_weight_key=ref_weight_key,
                bias_source=bias_unit.sources[0],
            )

        updated_units = [
            unit for i, unit in enumerate(updated_units) if i not in consumed_bias_indices
        ]

        if ref_mode == "unfolded":
            tstream = ref_handler.async_stream(
                list(time_keys.values()),
                batch_size=1,
                prefetch_batches=1,
                pin_memory=False,
            )
            time_tensors = {}
            try:
                for batch in tstream:
                    for k, t in batch:
                        time_tensors[k] = t
                mean_cpu, basis_cpu = _fold_centered_curve_basis(
                    time_tensors[time_keys["w1"]],
                    time_tensors[time_keys["b1"]],
                    time_tensors[time_keys["w2"]],
                    time_tensors[time_keys["b2"]],
                    1025,
                    curve_rank,
                    device,
                )
            finally:
                time_tensors.clear()
                for k in time_keys.values():
                    ref_handler.mark_processed(k)
                tstream.close()
                cleanup_after_operation()
        else:
            assert table_key is not None
            tstream = ref_handler.async_stream(
                [table_key],
                batch_size=1,
                prefetch_batches=1,
                pin_memory=False,
            )
            table_tensor = None
            try:
                table_tensor = next(tstream)[0][1]
                mean_cpu, basis_cpu = _compute_folded_table_transform(table_tensor, device)
            finally:
                del table_tensor
                ref_handler.mark_processed(table_key)
                tstream.close()
                cleanup_after_operation()

        return updated_units, ref_handler, mean_cpu, basis_cpu, ref_mode
    except Exception:
        ref_handler.__exit__(None, None, None)
        raise


def _validate_adaln_shapes(
    w_folded: torch.Tensor | None,
    base_w: torch.Tensor,
    mean_cpu: torch.Tensor,
    basis_cpu: torch.Tensor,
    label: str,
) -> None:
    if base_w.ndim != 2 or base_w.shape[1] != mean_cpu.shape[0]:
        raise ValueError(
            f"Reference AdaLN weight for '{label}' has shape {list(base_w.shape)}, expected [*, {mean_cpu.shape[0]}]"
        )
    if w_folded is not None:
        if w_folded.ndim != 2:
            raise ValueError(f"AdaLN weight for '{label}' must be a 2D matrix")
        if w_folded.shape[0] != base_w.shape[0]:
            raise ValueError(
                f"AdaLN output dimension mismatch for '{label}': adapter={w_folded.shape[0]}, base={base_w.shape[0]}"
            )
        if w_folded.shape[1] != basis_cpu.shape[0]:
            raise ValueError(
                f"AdaLN rank mismatch for '{label}': adapter={list(w_folded.shape)}, basis={list(basis_cpu.shape)}"
            )


def _resolve_aligned_basis(
    wf_dev: torch.Tensor,
    bw_dev: torch.Tensor,
    basis_cpu: torch.Tensor,
    aligned_basis_cpu: torch.Tensor | None,
    calc_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align SVD basis row signs once against the first weighted AdaLN block."""
    if aligned_basis_cpu is None:
        raw_basis_dev = basis_cpu.to(calc_device, torch.float32)
        proj = bw_dev @ raw_basis_dev.T
        signs = torch.where((wf_dev * proj).sum(dim=0) >= 0, 1.0, -1.0)
        basis_dev = raw_basis_dev * signs[:, None]
        cur_basis = basis_dev.cpu().contiguous()
        del raw_basis_dev, proj, signs
        return basis_dev, cur_basis
    return aligned_basis_cpu.to(calc_device, torch.float32), aligned_basis_cpu


def _transform_adaln_unit(
    w_folded: torch.Tensor | None,
    b_folded: torch.Tensor | None,
    base_w: torch.Tensor,
    mean_cpu: torch.Tensor,
    basis_cpu: torch.Tensor,
    aligned_basis_cpu: torch.Tensor | None,
    label: str,
    ref_mode: str,
    device: torch.device,
) -> tuple[list[tuple[str, torch.Tensor]], torch.Tensor]:
    """Lift folded AdaLN to LoRA (`unfolded`) or align/re-center `.set_weight` (`folded`)."""
    _validate_adaln_shapes(w_folded, base_w, mean_cpu, basis_cpu, label)

    def _compute(calc_device: torch.device) -> tuple[list[tuple[str, torch.Tensor]], torch.Tensor]:
        bw_dev = base_w.to(calc_device, torch.float32)
        mean_dev = mean_cpu.to(calc_device, torch.float32)

        if w_folded is None:
            basis_out = basis_cpu if aligned_basis_cpu is None else aligned_basis_cpu
            assert b_folded is not None
            b_adj = (
                b_folded.to(calc_device, torch.float32) - bw_dev @ mean_dev
            ).to(dtype=b_folded.dtype).cpu().contiguous()
            del bw_dev, mean_dev
            return [(f"{label}.bias.set_weight", b_adj)], basis_out

        wf_dev = w_folded.to(calc_device, torch.float32)
        basis_dev, cur_basis = _resolve_aligned_basis(
            wf_dev, bw_dev, basis_cpu, aligned_basis_cpu, calc_device
        )

        if ref_mode == "folded":
            w_target_dev = wf_dev @ basis_dev
            outputs: list[tuple[str, torch.Tensor]] = [
                (
                    f"{label}.set_weight",
                    w_target_dev.to(dtype=w_folded.dtype).cpu().contiguous(),
                )
            ]
            if b_folded is not None:
                b_adj = (
                    b_folded.to(calc_device, torch.float32) - w_target_dev @ mean_dev
                ).to(dtype=b_folded.dtype).cpu().contiguous()
                outputs.append((f"{label}.bias.set_weight", b_adj))
            elif float(mean_dev.norm().item()) >= 1e-3:
                diff_b = (
                    (bw_dev - w_target_dev) @ mean_dev
                ).to(dtype=w_folded.dtype).cpu().contiguous()
                outputs.append((f"{label}.diff_b", diff_b))
            del bw_dev, mean_dev, wf_dev, basis_dev, w_target_dev
            return outputs, cur_basis

        lora_b_f32 = wf_dev - bw_dev @ basis_dev.T
        lora_a = basis_dev.to(dtype=w_folded.dtype).cpu().contiguous()
        lora_b = lora_b_f32.to(dtype=w_folded.dtype).cpu().contiguous()

        lora_mean_shift = lora_b_f32 @ (basis_dev @ mean_dev)
        outputs = [
            (f"{label}.lora_A.weight", lora_a),
            (f"{label}.lora_B.weight", lora_b),
        ]
        if b_folded is not None:
            b_unfolded = (
                b_folded.to(calc_device, torch.float32) - (bw_dev @ mean_dev + lora_mean_shift)
            ).to(dtype=b_folded.dtype).cpu().contiguous()
            outputs.append((f"{label}.bias.set_weight", b_unfolded))
        else:
            diff_b = (-lora_mean_shift).to(dtype=w_folded.dtype).cpu().contiguous()
            outputs.append((f"{label}.diff_b", diff_b))

        del bw_dev, mean_dev, wf_dev, basis_dev, lora_b_f32, lora_mean_shift
        return outputs, cur_basis

    try:
        return _compute(device)
    except (torch.cuda.OutOfMemoryError, RuntimeError):
        if device.type == "cpu":
            raise
        cleanup_after_operation()
        return _compute(torch.device("cpu"))


def convert_minimax_h3_diffusers_lora(
    input_path: str,
    output_path: str,
    reference_model_path: str | None = None,
) -> str:
    """Stream and convert Diffusers MiniMax H3 LoRA into ComfyUI native format."""
    if os.path.normcase(os.path.abspath(input_path)) == os.path.normcase(
        os.path.abspath(output_path)
    ):
        raise ValueError("Output path must differ from the source LoRA path")

    compute_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    handler = MemoryEfficientSafeOpen(input_path, low_memory=True)
    ref_handler: MemoryEfficientSafeOpen | None = None
    try:
        inspect_low_bit_input(handler, f"LoRA ({input_path})", "MiniMax H3 LoRA Convert")
        keys = list(handler.keys())
        source_count = len(keys)
        units = _build_plan(keys)
        units, ref_handler, mean_cpu, basis_cpu, ref_mode = _prepare_adaln_unfolding(
            handler, units, reference_model_path, compute_device
        )
        aligned_basis_cpu: torch.Tensor | None = None

        metadata = {str(k): str(v) for k, v in (handler.metadata() or {}).items()}
        metadata.update(
            {
                "modelutils_conversion": "diffusers_minimax_h3_to_comfyui",
                "modelutils_qkv_fusion": "lossless_block_diagonal",
                "modelutils_mlp_swiglu": "swapped_gate_value",
            }
        )
        if any(unit.qkv and not unit.set_weight and len(unit.qkv_parts) < 3 for unit in units):
            metadata["modelutils_partial_qkv"] = "zero_padded"
        if basis_cpu is not None:
            if ref_mode == "folded":
                metadata["modelutils_adaln_align"] = (
                    f"rank{basis_cpu.shape[0]}_folded_to_reference"
                )
            else:
                metadata["modelutils_adaln_unfold"] = (
                    f"rank{basis_cpu.shape[0]}_affine_to_lora"
                )

        progress = comfy.utils.ProgressBar(len(units))
        output_count = 0
        fused_qkv_count = 0
        partial_qkv_count = 0
        set_weight_count = 0
        unfolded_adaln_count = 0
        aligned_adaln_count = 0

        with atomic_uel_writer(output_path, metadata) as writer:
            for unit in units:
                stream = handler.async_stream(
                    list(unit.sources),
                    batch_size=1,
                    prefetch_batches=1,
                    pin_memory=False,
                )
                tensors = {}
                try:
                    for batch in stream:
                        for k, t in batch:
                            tensors[k] = t

                    if unit.ref_weight_key is not None:
                        if ref_handler is None or mean_cpu is None or basis_cpu is None:
                            raise RuntimeError("Reference base model state unavailable for AdaLN unfolding")
                        rstream = ref_handler.async_stream(
                            [unit.ref_weight_key],
                            batch_size=1,
                            prefetch_batches=1,
                            pin_memory=False,
                        )
                        base_w = None
                        try:
                            base_w = next(rstream)[0][1]
                            weight_src = (
                                None if unit.bias_source == unit.sources[0] else unit.sources[0]
                            )
                            w_folded = tensors[weight_src] if weight_src is not None else None
                            b_folded = (
                                tensors[unit.bias_source] if unit.bias_source is not None else None
                            )
                            outputs, aligned_basis_cpu = _transform_adaln_unit(
                                w_folded,
                                b_folded,
                                base_w,
                                mean_cpu,
                                basis_cpu,
                                aligned_basis_cpu,
                                unit.target,
                                ref_mode,
                                compute_device,
                            )
                            writer.write_batch(outputs)
                            output_count += len(outputs)
                            if unit.bias_source is not None:
                                set_weight_count += 1
                            if weight_src is not None:
                                if ref_mode == "folded":
                                    set_weight_count += 1
                                    aligned_adaln_count += 1
                                else:
                                    unfolded_adaln_count += 1
                            del outputs, w_folded, b_folded
                        finally:
                            del base_w
                            ref_handler.mark_processed(unit.ref_weight_key)
                            rstream.close()
                    elif unit.set_weight:
                        if unit.qkv:
                            full_tensor = _convert_qkv_full_weight(tensors, unit.sources)
                            fused_qkv_count += 1
                        elif unit.is_swiglu:
                            full_tensor = _swap_swiglu_rows(
                                tensors[unit.sources[0]], unit.target
                            )
                        else:
                            full_tensor = tensors[unit.sources[0]].contiguous()
                        writer.write_batch([(unit.target, full_tensor)])
                        del full_tensor
                        output_count += 1
                        set_weight_count += 1
                    else:
                        if unit.qkv:
                            down, up = _convert_qkv(tensors, unit.sources, unit.qkv_parts)
                            fused_qkv_count += 1
                            if len(unit.qkv_parts) < 3:
                                partial_qkv_count += 1
                        elif unit.is_swiglu:
                            down_key, up_key = unit.sources
                            down, up = _convert_swiglu(
                                tensors[down_key], tensors[up_key], unit.target
                            )
                        else:
                            down_key, up_key = unit.sources
                            down = tensors[down_key].contiguous()
                            up = tensors[up_key].contiguous()
                            _validate_pair(down, up, unit.target)

                        writer.write_batch(
                            [
                                (f"{unit.target}.lora_A.weight", down),
                                (f"{unit.target}.lora_B.weight", up),
                            ]
                        )
                        del down, up
                        output_count += 2
                finally:
                    tensors.clear()
                    for key in unit.sources:
                        handler.mark_processed(key)
                    stream.close()

                progress.update(1)
    finally:
        if ref_handler is not None:
            ref_handler.__exit__(None, None, None)
        handler.__exit__(None, None, None)
        cleanup_after_operation()

    lines = [
        "MiniMax H3 Diffusers LoRA conversion complete",
        f"Source tensors: {source_count}",
        f"Output tensors: {output_count}",
        f"Fused QKV modules: {fused_qkv_count}",
        f"Partial QKV modules zero-padded: {partial_qkv_count}",
        f"Full replacement tensors (.set_weight): {set_weight_count}",
        f"Unfolded AdaLN LoRA modules: {unfolded_adaln_count}",
        f"Aligned folded AdaLN modules: {aligned_adaln_count}",
        f"Output size: {os.path.getsize(output_path)} bytes",
        f"Output: {output_path}",
    ]
    return "\n".join(lines)


class MiniMaxH3DiffusersLoRAConvert(io.ComfyNode):
    """Convert Diffusers MiniMax H3 LoRAs to ComfyUI's native layout."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3DiffusersLoRAConvert",
            display_name="MiniMax H3 Diffusers LoRA Convert",
            category="ModelUtils/LoRA",
            description="Converts Diffusers/PEFT MiniMax H3 LoRAs and full non-LoRA replacement weights/biases to ComfyUI's native layout (lossless block-diagonal QKV, SwiGLU-aligned MLP, .set_weight patches, and optional AdaLN adaptation to unfolded or differently-folded reference models).",
            inputs=[
                io.Combo.Input(
                    "lora_name",
                    options=folder_paths.get_filename_list("loras"),
                    tooltip="Diffusers-format MiniMax H3 LoRA to convert.",
                ),
                io.String.Input(
                    "output_filename",
                    default="minimax_h3_comfyui",
                    tooltip="Output filename without extension, written under ComfyUI's LoRA directory.",
                ),
                io.Combo.Input(
                    "reference_base_model",
                    options=["None"] + list(folder_paths.get_filename_list("diffusion_models")),
                    default="None",
                    optional=True,
                    tooltip="Optional MiniMax H3 base model: select an unpruned model (e.g. minimax_h3_fl2va_bf16) to unfold rank-8 AdaLN weights into LoRA factors, or a pruned/folded model to align centered-PCA AdaLN weights/biases to its exact adaln_t_table basis.",
                ),
            ],
            outputs=[
                io.AnyType.Output(display_name="output_path"),
                io.String.Output(display_name="conversion_report"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        lora_name: str,
        output_filename: str,
        reference_base_model: str = "None",
    ) -> io.NodeOutput:
        input_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        reference_model_path = None
        if reference_base_model and reference_base_model != "None":
            reference_model_path = folder_paths.get_full_path_or_raise(
                "diffusion_models", reference_base_model
            )
        output_path, output_name = canonical_model_artifact_path(
            "loras", output_filename
        )
        report = convert_minimax_h3_diffusers_lora(
            input_path, output_path, reference_model_path=reference_model_path
        )
        return io.NodeOutput(output_name, report)
