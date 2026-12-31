from __future__ import annotations

import fnmatch
import json
import math
import os
import re

import comfy.utils
from comfy_api.latest import io
import folder_paths
import torch
from unifiedefficientloader import MemoryEfficientSafeOpen

from .artifact_paths import canonical_model_artifact_path
from .device_utils import cleanup_after_operation
from .quantization_guard import inspect_low_bit_input
from .uel_io import atomic_uel_writer


def _compile_patterns(pattern_string: str, glob_mode: bool = False) -> list:
    """Compile newline or whitespace separated patterns."""
    if not pattern_string or not pattern_string.strip():
        return []
    patterns = []
    for pattern in pattern_string.split():
        if not pattern:
            continue
        if glob_mode:
            patterns.append(pattern)
        else:
            try:
                patterns.append(re.compile(pattern))
            except re.error as e:
                raise ValueError(f"Invalid regex pattern '{pattern}': {e}") from e
    return patterns


def _matches_any_pattern(key: str, patterns: list, glob_mode: bool = False) -> bool:
    if not patterns:
        return False
    if glob_mode:
        return any(fnmatch.fnmatch(key, f"*{p}*") for p in patterns)
    return any(p.search(key) is not None for p in patterns)


def time_embedding_curve(
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    grid_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample silu(time_embedder(t)) on the curve grid."""
    t = torch.linspace(0.0, 1.0, grid_size, dtype=torch.float32, device=device)
    half = w1.shape[1] // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, dtype=torch.float32, device=device)
        / half
    )
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    w1_d, b1_d, w2_d, b2_d = (x.to(device, torch.float32) for x in (w1, b1, w2, b2))
    hidden = torch.nn.functional.silu(emb @ w1_d.T + b1_d)
    return torch.nn.functional.silu(hidden @ w2_d.T + b2_d)


def _canonicalize_svd_signs(
    u: torch.Tensor,
    vh: torch.Tensor,
    target_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce deterministic singular vector signs across CPU and CUDA backends."""
    u_r = u[:, :target_rank]
    vh_r = vh[:target_rank, :]
    col_indices = u_r.abs().argmax(dim=0)
    signs = torch.where(
        u_r[col_indices, torch.arange(target_rank, device=u_r.device)] >= 0,
        1.0,
        -1.0,
    )
    return u_r * signs[None, :], vh_r * signs[:, None]


def _fold_curve_basis(
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    grid_size: int,
    rank: int,
    device: torch.device,
    *,
    centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
    """Calculate SVD curve basis, adaln_t_table, and optional curve mean."""
    def _compute(calc_device: torch.device):
        curve = time_embedding_curve(w1, b1, w2, b2, grid_size, calc_device)
        mean = curve.mean(dim=0) if centered else None
        target = curve - mean if mean is not None else curve
        u, s, vh = torch.linalg.svd(target, full_matrices=False)
        target_rank = min(rank, vh.shape[0])
        u_r, vh_r = _canonicalize_svd_signs(u, vh, target_rank)
        table = u_r * s[:target_rank]
        basis = vh_r.T
        recon = table @ basis.T + (mean if mean is not None else 0.0)
        error = ((recon - curve).norm() / curve.norm()).item()
        return (
            table.float().cpu().contiguous(),
            basis.float().cpu().contiguous(),
            mean.float().cpu().contiguous() if mean is not None else None,
            error,
        )

    try:
        return _compute(device)
    except (torch.cuda.OutOfMemoryError, RuntimeError):
        cleanup_after_operation()
        return _compute(torch.device("cpu"))


def _detect_time_embedder_keys(all_keys: list[str]) -> tuple[str, dict[str, str]]:
    for prefix in ("", "diffusion_model.", "model.diffusion_model."):
        candidates = {
            "w1": f"{prefix}time_embedder.proj_in.weight",
            "b1": f"{prefix}time_embedder.proj_in.bias",
            "w2": f"{prefix}time_embedder.proj_out.weight",
            "b2": f"{prefix}time_embedder.proj_out.bias",
        }
        if all(k in all_keys for k in candidates.values()):
            return prefix, candidates
    raise KeyError(
        "Model is missing required time_embedder projection tensors (proj_in/proj_out)."
    )


def _is_adaln(key: str) -> bool:
    return ".adaln_proj.linear." in key or key.startswith("adaln_proj.linear.")


def _adaln_stem(key: str) -> str | None:
    if key.endswith(".weight"):
        return key[: -len(".weight")]
    if key.endswith(".bias"):
        return key[: -len(".bias")]
    return None


def _plan_adaln_units(
    keys: list[str],
    compiled_excludes: list,
    compiled_discards: list,
    glob_patterns: bool,
    include_mode: bool,
    *,
    keep_mode: bool = False,
    pair_bias: bool,
) -> list[tuple[str, tuple[str, ...]]]:
    """Group keys into bounded single-tensor or (weight, bias) AdaLN work units."""
    key_set = set(keys)
    consumed: set[str] = set()
    units: list[tuple[str, tuple[str, ...]]] = []

    def _should_discard(k: str) -> bool:
        matched = _matches_any_pattern(k, compiled_discards, glob_patterns)
        return (not matched) if keep_mode else matched

    def _should_fold(k: str) -> bool:
        matched = _matches_any_pattern(k, compiled_excludes, glob_patterns)
        return matched if include_mode else not matched

    for key in keys:
        if key in consumed:
            continue
        if _should_discard(key):
            units.append(("discard", (key,)))
            continue
        if not _is_adaln(key):
            units.append(("preserve", (key,)))
            continue
        if not _should_fold(key):
            units.append(("preserve", (key,)))
            continue

        stem = _adaln_stem(key)
        w_key = f"{stem}.weight" if stem is not None else None
        b_key = f"{stem}.bias" if stem is not None else None
        if (
            pair_bias
            and w_key in key_set
            and b_key in key_set
            and not _should_discard(w_key)
            and not _should_discard(b_key)
            and _should_fold(w_key)
            and _should_fold(b_key)
        ):
            consumed.add(w_key)
            consumed.add(b_key)
            units.append(("adaln_pair", (w_key, b_key)))
        else:
            units.append(("adaln_single", (key,)))
    return units


def _align_basis_from_table(
    table_a: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    device: torch.device,
    *,
    centered: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    """Recover [time_embed_dim, rank] basis aligned to a checkpoint's adaln_t_table."""
    def _compute(calc_device: torch.device):
        table_dev = table_a.to(calc_device, torch.float32)
        curve = time_embedding_curve(w1, b1, w2, b2, table_dev.shape[0], calc_device)
        mean = curve.mean(dim=0) if centered else None
        target = curve - mean if mean is not None else curve
        basis = torch.linalg.lstsq(table_dev, target).solution.T
        recon = table_dev @ basis.T + (mean if mean is not None else 0.0)
        error = ((recon - curve).norm() / curve.norm()).item()
        return (
            basis.float().cpu().contiguous(),
            mean.float().cpu().contiguous() if mean is not None else None,
            error,
        )

    try:
        return _compute(device)
    except (torch.cuda.OutOfMemoryError, RuntimeError):
        cleanup_after_operation()
        return _compute(torch.device("cpu"))


def fold_minimax_h3_diffusion_model(
    input_path: str,
    output_path: str,
    *,
    exclude_patterns: str = "",
    include_mode: bool = False,
    discard_patterns: str = "",
    keep_mode: bool = False,
    glob_patterns: bool = False,
    curve_rank: int = 8,
    curve_grid: int = 1025,
    process_device: str = "cuda",
    centered: bool = True,
) -> str:
    """Stream and fold MiniMax H3 AdaLN linears in a diffusion model."""
    if os.path.normcase(os.path.abspath(input_path)) == os.path.normcase(
        os.path.abspath(output_path)
    ):
        raise ValueError("Output path must differ from the source model path.")

    device = torch.device(
        process_device if torch.cuda.is_available() and process_device == "cuda" else "cpu"
    )

    compiled_excludes = _compile_patterns(exclude_patterns, glob_patterns)
    compiled_discards = _compile_patterns(discard_patterns, glob_patterns)

    handler = MemoryEfficientSafeOpen(input_path, low_memory=True)
    try:
        inspect_low_bit_input(handler, f"Model ({input_path})", "MiniMax H3 Fold AdaLN")
        all_keys = list(handler.keys())
        prefix, time_keys = _detect_time_embedder_keys(all_keys)

        def _should_discard(k: str) -> bool:
            matched = _matches_any_pattern(k, compiled_discards, glob_patterns)
            return (not matched) if keep_mode else matched

        # Determine whether any surviving AdaLN layers are folded or kept full width
        any_adaln_folded = False
        any_adaln_kept_unfolded = False
        for k in all_keys:
            if _is_adaln(k) and not _should_discard(k):
                matched = _matches_any_pattern(k, compiled_excludes, glob_patterns)
                should_fold = matched if include_mode else not matched
                if should_fold:
                    any_adaln_folded = True
                else:
                    any_adaln_kept_unfolded = True
                if any_adaln_folded and any_adaln_kept_unfolded:
                    break

        table = None
        basis = None
        mean = None
        error = 0.0
        if any_adaln_folded:
            # Step 1: Load time embedder and calculate basis
            stream = handler.async_stream(
                list(time_keys.values()),
                batch_size=1,
                prefetch_batches=1,
                pin_memory=False,
            )
            time_tensors = {}
            try:
                for batch in stream:
                    for k, t in batch:
                        time_tensors[k] = t
                table, basis, mean, error = _fold_curve_basis(
                    time_tensors[time_keys["w1"]],
                    time_tensors[time_keys["b1"]],
                    time_tensors[time_keys["w2"]],
                    time_tensors[time_keys["b2"]],
                    curve_grid,
                    curve_rank,
                    device,
                    centered=centered,
                )
            finally:
                time_tensors.clear()
                for k in time_keys.values():
                    handler.mark_processed(k)
                stream.close()

        metadata = dict(handler.metadata() or {})
        if any_adaln_folded and table is not None:
            if "config" in metadata:
                try:
                    cfg = json.loads(metadata["config"])
                    if isinstance(cfg, dict):
                        tf = cfg.setdefault("transformer", {})
                        tf["adaln_curve_grid"] = table.shape[0]
                        tf["time_embed_dim"] = table.shape[1]
                        metadata["config"] = json.dumps(cfg, separators=(",", ":"))
                except Exception:
                    pass
            fold_tag = "centered" if centered else "curve"
            metadata["modelutils_adaln_fold"] = f"rank{table.shape[1]}_{fold_tag}_grid_{table.shape[0]}"

        table_key = f"{prefix}adaln_t_table"
        time_embedder_prefix = f"{prefix}time_embedder."

        counts = {
            "folded": 0,
            "preserved": 0,
            "discarded": 0,
            "time_embedder_dropped": 0,
        }

        basis_device = basis.to(device) if basis is not None else None
        mean_device = mean.to(device) if mean is not None else None

        with atomic_uel_writer(output_path, metadata) as writer:
            if any_adaln_folded and table is not None:
                writer.write_batch([(table_key, table)])

            remaining_keys = [k for k in all_keys if k != table_key]
            work_units = _plan_adaln_units(
                remaining_keys,
                compiled_excludes,
                compiled_discards,
                glob_patterns,
                include_mode,
                keep_mode=keep_mode,
                pair_bias=centered,
            )
            progress = comfy.utils.ProgressBar(len(remaining_keys))

            for kind, unit_keys in work_units:
                if kind == "discard":
                    counts["discarded"] += len(unit_keys)
                    for k in unit_keys:
                        handler.mark_processed(k)
                    progress.update(len(unit_keys))
                    continue

                if kind == "preserve" and unit_keys[0].startswith(time_embedder_prefix) and not any_adaln_kept_unfolded:
                    counts["time_embedder_dropped"] += 1
                    handler.mark_processed(unit_keys[0])
                    progress.update(1)
                    continue

                tstream = handler.async_stream(
                    list(unit_keys), batch_size=1, prefetch_batches=1, pin_memory=False
                )
                tensors: dict[str, torch.Tensor] = {}
                try:
                    for batch in tstream:
                        for k, t in batch:
                            tensors[k] = t

                    if kind == "preserve":
                        key = unit_keys[0]
                        writer.write_batch([(key, tensors[key].contiguous())])
                        counts["preserved"] += 1
                    elif kind == "adaln_single":
                        key = unit_keys[0]
                        tensor = tensors[key]
                        if key.endswith(".weight"):
                            if tensor.ndim != 2 or tensor.shape[1] != basis.shape[0]:
                                raise ValueError(
                                    f"{key} has shape {tuple(tensor.shape)}, expected [*, {basis.shape[0]}]"
                                )
                            folded_w = (
                                tensor.to(device, torch.float32) @ basis_device
                            ).to(torch.float16).cpu().contiguous()
                            writer.write_batch([(key, folded_w)])
                            del folded_w
                        else:
                            writer.write_batch([(key, tensor.to(torch.float32).contiguous())])
                        counts["folded"] += 1
                    else:  # adaln_pair: (w_key, b_key)
                        w_key, b_key = unit_keys
                        w_tensor = tensors[w_key]
                        b_tensor = tensors[b_key]
                        if w_tensor.ndim != 2 or w_tensor.shape[1] != basis.shape[0]:
                            raise ValueError(
                                f"{w_key} has shape {tuple(w_tensor.shape)}, expected [*, {basis.shape[0]}]"
                            )
                        w_f32 = w_tensor.to(device, torch.float32)
                        folded_w = (w_f32 @ basis_device).to(torch.float16).cpu().contiguous()
                        if mean_device is not None:
                            folded_b = (
                                w_f32 @ mean_device + b_tensor.to(device, torch.float32)
                            ).to(torch.float32).cpu().contiguous()
                        else:
                            folded_b = b_tensor.to(torch.float32).contiguous()
                        writer.write_batch([(w_key, folded_w), (b_key, folded_b)])
                        del w_f32, folded_w, folded_b
                        counts["folded"] += 2
                finally:
                    tensors.clear()
                    for k in unit_keys:
                        handler.mark_processed(k)
                    tstream.close()

                progress.update(len(unit_keys))
    finally:
        handler.__exit__(None, None, None)
        cleanup_after_operation()

    report_lines = [
        "MiniMax H3 AdaLN Fold complete",
        f"Mode: {'centered_pca' if centered else 'uncentered_svd'}, curve rank: {curve_rank}, grid points: {curve_grid}",
        f"Reconstruction relative error: {error:.4e}",
        f"AdaLN layers folded: {counts['folded']}",
        f"Tensors preserved: {counts['preserved']}",
        f"Tensors discarded: {counts['discarded']}",
        f"Time embedder dropped: {counts['time_embedder_dropped']}",
        f"Output size: {os.path.getsize(output_path)} bytes",
        f"Output: {output_path}",
    ]
    return "\n".join(report_lines)


class MiniMaxH3FoldAdaLN(io.ComfyNode):
    """Folds MiniMax H3 AdaLN conditioning linears onto a low-rank curve basis.

    Technical details:
    Full-width AdaLN linear weights [*, 2688] are projected onto a rank-8 SVD basis
    of the silu(time_embedder) curve sampled across a 1025-point grid of t in [0, 1].
    In centered mode (matching Comfy-Org/MiniMax-H3 FL2VA & pi-H3):
      mean = mean(X),  X - mean = U S V^T
      adaln_t_table = U_8 S_8 (FP32),  W' = W V_8 (FP16),  b' = W mean + b (FP16)
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FoldAdaLN",
            display_name="MiniMax H3 Fold AdaLN",
            category="ModelUtils/DiffusionModels",
            description="Compresses large MiniMax H3 models by folding time-conditioning layers into a small lookup table, matching official ComfyUI checkpoint formats.",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip="Select the original/uncompressed MiniMax H3 model file to fold.",
                ),
                io.String.Input(
                    "output_filename",
                    default="minimax_h3_folded",
                    tooltip="Name for the new folded model file, saved in your diffusion_models folder.",
                ),
                io.String.Input(
                    "discard_patterns",
                    default="",
                    multiline=True,
                    tooltip="Layers to completely remove from the final file (one name or pattern per line). Useful to strip parts you do not need.",
                ),
                io.Boolean.Input(
                    "glob_patterns",
                    default=False,
                    tooltip="Enable simple wildcard matching (* to match anything). If unchecked, uses regular expressions.",
                ),
                io.Int.Input(
                    "curve_rank",
                    default=8,
                    min=1,
                    max=64,
                    step=1,
                    tooltip="Compression size for the time schedule table. Leave at 8 to match standard ComfyUI MiniMax H3 models.",
                ),
                io.Int.Input(
                    "curve_grid",
                    default=1025,
                    min=65,
                    max=4097,
                    step=64,
                    tooltip="Sampling resolution for the time schedule curve. Leave at 1025 to match standard ComfyUI MiniMax H3 models.",
                ),
                io.Combo.Input(
                    "process_device",
                    options=["cuda", "cpu"],
                    default="cuda",
                    tooltip="Hardware device used to perform the math. Use cuda (GPU) for speed, or cpu if you run low on VRAM.",
                ),
                io.Boolean.Input(
                    "centered",
                    default=True,
                    tooltip="Center the time-embedding curve before SVD and fold W @ mean into AdaLN biases (required to match Comfy-Org/MiniMax-H3 FL2VA pruned models and pi-H3 adapters). Disable only for legacy uncentered ref2va folds.",
                ),
                io.String.Input(
                    "exclude_patterns",
                    default="",
                    multiline=True,
                    tooltip="Specific layers to skip folding, keeping them at their original full size (one name or pattern per line).",
                ),
                io.Boolean.Input(
                    "include_mode",
                    default=False,
                    tooltip="Invert the exclude filter: only fold layers matching the pattern, and keep everything else untouched.",
                ),
                io.Boolean.Input(
                    "keep_mode",
                    default=False,
                    tooltip="Invert Discard Patterns into a whitelist: only keep matching layers, and omit nonmatching layers without loading them.",
                ),
            ],
            outputs=[
                io.AnyType.Output(display_name="output_path"),
                io.String.Output(display_name="report"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        output_filename: str,
        discard_patterns: str = "",
        glob_patterns: bool = False,
        curve_rank: int = 8,
        curve_grid: int = 1025,
        process_device: str = "cuda",
        centered: bool = True,
        exclude_patterns: str = "",
        include_mode: bool = False,
        keep_mode: bool = False,
    ) -> io.NodeOutput:
        input_path = folder_paths.get_full_path_or_raise(
            "diffusion_models", model_name
        )
        output_path, output_name = canonical_model_artifact_path(
            "diffusion_models", output_filename
        )
        report = fold_minimax_h3_diffusion_model(
            input_path,
            output_path,
            exclude_patterns=exclude_patterns,
            include_mode=include_mode,
            discard_patterns=discard_patterns,
            keep_mode=keep_mode,
            glob_patterns=glob_patterns,
            curve_rank=curve_rank,
            curve_grid=curve_grid,
            process_device=process_device,
            centered=centered,
        )
        return io.NodeOutput(output_name, report)


def unfold_minimax_h3_diffusion_model(
    model_a_path: str,
    model_b_path: str,
    output_path: str,
    *,
    exclude_patterns: str = "",
    include_mode: bool = False,
    discard_patterns: str = "",
    keep_mode: bool = False,
    glob_patterns: bool = False,
    curve_rank: int = 8,
    curve_grid: int = 1025,
    process_device: str = "cuda",
) -> str:
    """Stream and reconstruct unfolded MiniMax H3 AdaLN linears using a reference base model."""
    if os.path.normcase(os.path.abspath(model_a_path)) == os.path.normcase(
        os.path.abspath(output_path)
    ):
        raise ValueError("Output path must differ from the folded model (Model A) path.")
    if os.path.normcase(os.path.abspath(model_b_path)) == os.path.normcase(
        os.path.abspath(output_path)
    ):
        raise ValueError("Output path must differ from the base model (Model B) path.")

    device = torch.device(
        process_device if torch.cuda.is_available() and process_device == "cuda" else "cpu"
    )

    compiled_excludes = _compile_patterns(exclude_patterns, glob_patterns)
    compiled_discards = _compile_patterns(discard_patterns, glob_patterns)

    handler_a = MemoryEfficientSafeOpen(model_a_path, low_memory=True)
    handler_b = MemoryEfficientSafeOpen(model_b_path, low_memory=True)

    try:
        inspect_low_bit_input(handler_a, f"Model A ({model_a_path})", "MiniMax H3 Unfold AdaLN")
        inspect_low_bit_input(handler_b, f"Model B ({model_b_path})", "MiniMax H3 Unfold AdaLN")

        all_keys_a = list(handler_a.keys())
        all_keys_b = list(handler_b.keys())

        prefix_b, time_keys_b = _detect_time_embedder_keys(all_keys_b)
        prefix_a = "diffusion_model." if any(k.startswith("diffusion_model.") for k in all_keys_a) else ""
        table_key_a = f"{prefix_a}adaln_t_table"

        def _should_discard(k: str) -> bool:
            matched = _matches_any_pattern(k, compiled_discards, glob_patterns)
            return (not matched) if keep_mode else matched

        any_adaln_unfolded = False
        for k in all_keys_a:
            if k != table_key_a and _is_adaln(k) and not _should_discard(k):
                matched = _matches_any_pattern(k, compiled_excludes, glob_patterns)
                should_unfold = matched if include_mode else not matched
                if should_unfold:
                    any_adaln_unfolded = True
                    break

        metadata = dict(handler_a.metadata() or {})
        basis = None
        basis_device = None
        mean_device = None
        time_tensors_b: dict[str, torch.Tensor] = {}

        if any_adaln_unfolded:
            table_a = None
            if table_key_a in all_keys_a:
                tstream_a = handler_a.async_stream(
                    [table_key_a],
                    batch_size=1,
                    prefetch_batches=1,
                    pin_memory=False,
                )
                try:
                    table_a = next(tstream_a)[0][1]
                finally:
                    handler_a.mark_processed(table_key_a)
                    tstream_a.close()

            fold_tag = str(metadata.get("modelutils_adaln_fold", ""))
            if "_centered_" in fold_tag:
                is_centered = True
            elif "_curve_" in fold_tag:
                is_centered = False
            elif table_a is not None:
                is_centered = bool(table_a.float().mean(dim=0).norm().item() < 1e-2)
            else:
                is_centered = False

            # Step 1: Compute or align basis from base model (Model B)
            tstream_b = handler_b.async_stream(
                list(time_keys_b.values()),
                batch_size=1,
                prefetch_batches=1,
                pin_memory=False,
            )
            try:
                for batch in tstream_b:
                    for k, t in batch:
                        time_tensors_b[k] = t
                if table_a is not None:
                    basis, mean_cpu, error = _align_basis_from_table(
                        table_a,
                        time_tensors_b[time_keys_b["w1"]],
                        time_tensors_b[time_keys_b["b1"]],
                        time_tensors_b[time_keys_b["w2"]],
                        time_tensors_b[time_keys_b["b2"]],
                        device,
                        centered=is_centered,
                    )
                else:
                    _, basis, mean_cpu, error = _fold_curve_basis(
                        time_tensors_b[time_keys_b["w1"]],
                        time_tensors_b[time_keys_b["b1"]],
                        time_tensors_b[time_keys_b["w2"]],
                        time_tensors_b[time_keys_b["b2"]],
                        curve_grid,
                        curve_rank,
                        device,
                        centered=is_centered,
                    )
            finally:
                del table_a
                for k in time_keys_b.values():
                    handler_b.mark_processed(k)
                tstream_b.close()

            basis_device = basis.to(device)
            mean_device = mean_cpu.to(device) if mean_cpu is not None else None

            if "config" in metadata:
                try:
                    cfg = json.loads(metadata["config"])
                    if isinstance(cfg, dict):
                        tf = cfg.setdefault("transformer", {})
                        tf.pop("adaln_curve_grid", None)
                        tf["time_embed_dim"] = basis.shape[0]
                        metadata["config"] = json.dumps(cfg, separators=(",", ":"))
                except Exception:
                    pass
            metadata["modelutils_adaln_unfold"] = f"reconstructed_rank{basis.shape[1]}_with_base"

        counts = {
            "unfolded": 0,
            "preserved": 0,
            "discarded": 0,
            "time_embedder_restored": 0,
        }

        with atomic_uel_writer(output_path, metadata) as writer:
            if any_adaln_unfolded:
                # Emit the 4 time_embedder tensors restored from Model B
                for _, base_k in time_keys_b.items():
                    target_k = f"{prefix_a}{base_k.removeprefix(prefix_b)}"
                    if not _should_discard(target_k):
                        writer.write_batch([(target_k, time_tensors_b[base_k])])
                        counts["time_embedder_restored"] += 1

            time_tensors_b.clear()

            remaining_keys_a = [k for k in all_keys_a if k != table_key_a]
            work_units = _plan_adaln_units(
                remaining_keys_a,
                compiled_excludes,
                compiled_discards,
                glob_patterns,
                include_mode,
                keep_mode=keep_mode,
                pair_bias=mean_device is not None,
            )
            progress = comfy.utils.ProgressBar(len(remaining_keys_a))

            def _unfold_from_base(
                w_key: str | None,
                w_folded_t: torch.Tensor | None,
                b_key: str | None,
                b_folded_t: torch.Tensor | None,
            ) -> None:
                stem = _adaln_stem(w_key if w_key is not None else b_key)
                assert stem is not None
                base_key = f"{prefix_b}{stem.removeprefix(prefix_a)}.weight"
                if base_key not in all_keys_b:
                    if w_key is not None:
                        raise KeyError(f"Matching base layer '{base_key}' not found in Model B.")
                    assert b_key is not None and b_folded_t is not None
                    writer.write_batch([(b_key, b_folded_t.contiguous())])
                    counts["preserved"] += 1
                    return
                bstream = handler_b.async_stream(
                    [base_key], batch_size=1, prefetch_batches=1, pin_memory=False
                )
                try:
                    base_w = next(bstream)[0][1]
                    if base_w.ndim != 2 or base_w.shape[1] != basis.shape[0]:
                        raise ValueError(
                            f"{base_key} in Model B has shape {tuple(base_w.shape)}, expected [*, {basis.shape[0]}]"
                        )
                    bw_f32 = base_w.to(device, torch.float32)
                    out_items: list[tuple[str, torch.Tensor]] = []
                    if w_key is not None and w_folded_t is not None:
                        w_folded = w_folded_t.to(device, torch.float32)
                        w_diff = w_folded - bw_f32 @ basis_device
                        w_unfolded = (bw_f32 + w_diff @ basis_device.T).to(base_w.dtype).cpu().contiguous()
                        out_items.append((w_key, w_unfolded))
                        counts["unfolded"] += 1
                        del w_folded, w_diff, w_unfolded
                    if b_key is not None and b_folded_t is not None:
                        if mean_device is not None:
                            b_unfolded = (
                                b_folded_t.to(device, torch.float32) - bw_f32 @ mean_device
                            ).to(b_folded_t.dtype).cpu().contiguous()
                        else:
                            b_unfolded = b_folded_t.contiguous()
                        out_items.append((b_key, b_unfolded))
                        counts["preserved"] += 1
                        del b_unfolded
                    writer.write_batch(out_items)
                    out_items.clear()
                    del bw_f32
                finally:
                    handler_b.mark_processed(base_key)
                    bstream.close()

            for kind, unit_keys in work_units:
                if kind == "discard":
                    counts["discarded"] += len(unit_keys)
                    for k in unit_keys:
                        handler_a.mark_processed(k)
                    progress.update(len(unit_keys))
                    continue

                astream = handler_a.async_stream(
                    list(unit_keys), batch_size=1, prefetch_batches=1, pin_memory=False
                )
                tensors_a: dict[str, torch.Tensor] = {}
                try:
                    for batch in astream:
                        for k, t in batch:
                            tensors_a[k] = t

                    if kind == "preserve":
                        key = unit_keys[0]
                        writer.write_batch([(key, tensors_a[key].contiguous())])
                        counts["preserved"] += 1
                    elif kind == "adaln_single":
                        key = unit_keys[0]
                        tensor_a = tensors_a[key]
                        if key.endswith(".weight"):
                            _unfold_from_base(key, tensor_a, None, None)
                        elif mean_device is not None and key.endswith(".bias"):
                            _unfold_from_base(None, None, key, tensor_a)
                        else:
                            writer.write_batch([(key, tensor_a.contiguous())])
                            counts["preserved"] += 1
                    else:  # adaln_pair: (w_key, b_key)
                        w_key, b_key = unit_keys
                        _unfold_from_base(w_key, tensors_a[w_key], b_key, tensors_a[b_key])
                finally:
                    tensors_a.clear()
                    for k in unit_keys:
                        handler_a.mark_processed(k)
                    astream.close()

                progress.update(len(unit_keys))
    finally:
        handler_a.__exit__(None, None, None)
        handler_b.__exit__(None, None, None)
        cleanup_after_operation()

    report_lines = [
        "MiniMax H3 AdaLN Unfold complete",
        f"Curve rank: {curve_rank}, grid points: {curve_grid}",
        f"Base basis reconstruction error: {error:.4e}",
        f"AdaLN layers unfolded: {counts['unfolded']}",
        f"Time embedder tensors restored: {counts['time_embedder_restored']}",
        f"Tensors preserved: {counts['preserved']}",
        f"Tensors discarded: {counts['discarded']}",
        f"Output size: {os.path.getsize(output_path)} bytes",
        f"Output: {output_path}",
    ]
    return "\n".join(report_lines)


class MiniMaxH3UnfoldAdaLN(io.ComfyNode):
    """Reconstruct full-width AdaLN linears [*, 2688] from a folded model and reference base model."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3UnfoldAdaLN",
            display_name="MiniMax H3 Unfold AdaLN",
            category="ModelUtils/DiffusionModels",
            description="Reconstructs full-width MiniMax H3 AdaLN linears [*, 2688] from a folded model (Model A) using a reference non-folded base model (Model B) to supply the time embedder and orthogonal dimensions.",
            inputs=[
                io.Combo.Input(
                    "model_a",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip="Select the folded MiniMax H3 model (Model A) to unfold.",
                ),
                io.Combo.Input(
                    "model_b",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip="Select the reference original/unfolded MiniMax H3 base model (Model B) to supply the time embedder and missing dimensions.",
                ),
                io.String.Input(
                    "output_filename",
                    default="minimax_h3_unfolded",
                    tooltip="Name for the reconstructed unfolded model file, saved in your diffusion_models folder.",
                ),
                io.String.Input(
                    "discard_patterns",
                    default="",
                    multiline=True,
                    tooltip="Layers to completely remove from the final file (one name or pattern per line). Useful to strip parts you do not need.",
                ),
                io.Boolean.Input(
                    "glob_patterns",
                    default=False,
                    tooltip="Enable simple wildcard matching (* to match anything). If unchecked, uses regular expressions.",
                ),
                io.Int.Input(
                    "curve_rank",
                    default=8,
                    min=1,
                    max=64,
                    step=1,
                    tooltip="Basis rank used when the model was folded (default 8, matching standard ComfyUI H3 checkpoints).",
                ),
                io.Int.Input(
                    "curve_grid",
                    default=1025,
                    min=65,
                    max=4097,
                    step=64,
                    tooltip="Sampling resolution used when the model was folded (default 1025, matching standard ComfyUI H3 checkpoints).",
                ),
                io.Combo.Input(
                    "process_device",
                    options=["cuda", "cpu"],
                    default="cuda",
                    tooltip="Hardware device used to perform the math. Use cuda (GPU) for speed, or cpu if you run low on VRAM.",
                ),
                io.String.Input(
                    "exclude_patterns",
                    default="",
                    multiline=True,
                    tooltip="Specific layers to skip unfolding, keeping them at their folded size (one name or pattern per line).",
                ),
                io.Boolean.Input(
                    "include_mode",
                    default=False,
                    tooltip="Invert the exclude filter: only unfold layers matching the pattern, and keep everything else untouched.",
                ),
                io.Boolean.Input(
                    "keep_mode",
                    default=False,
                    tooltip="Invert Discard Patterns into a whitelist: only keep matching layers, and omit nonmatching layers without loading them.",
                ),
            ],
            outputs=[
                io.AnyType.Output(display_name="output_path"),
                io.String.Output(display_name="report"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        model_a: str,
        model_b: str,
        output_filename: str,
        discard_patterns: str = "",
        glob_patterns: bool = False,
        curve_rank: int = 8,
        curve_grid: int = 1025,
        process_device: str = "cuda",
        exclude_patterns: str = "",
        include_mode: bool = False,
        keep_mode: bool = False,
    ) -> io.NodeOutput:
        model_a_path = folder_paths.get_full_path_or_raise(
            "diffusion_models", model_a
        )
        model_b_path = folder_paths.get_full_path_or_raise(
            "diffusion_models", model_b
        )
        output_path, output_name = canonical_model_artifact_path(
            "diffusion_models", output_filename
        )
        report = unfold_minimax_h3_diffusion_model(
            model_a_path,
            model_b_path,
            output_path,
            exclude_patterns=exclude_patterns,
            include_mode=include_mode,
            discard_patterns=discard_patterns,
            keep_mode=keep_mode,
            glob_patterns=glob_patterns,
            curve_rank=curve_rank,
            curve_grid=curve_grid,
            process_device=process_device,
        )
        return io.NodeOutput(output_name, report)
