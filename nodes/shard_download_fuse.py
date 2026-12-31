from contextlib import ExitStack
import json
import os
import shutil

import torch
from comfy.utils import ProgressBar
from comfy_api.latest import io
from huggingface_hub import HfApi, hf_hub_download
from unifiedefficientloader import MemoryEfficientSafeOpen

from .artifact_paths import (
    canonical_model_artifact_path,
    canonical_model_directory_path,
    ensure_model_folder_registered,
)
from .device_utils import cleanup_after_operation, prepare_for_large_operation
from .quantization_guard import write_preserved_tensor
from .uel_io import atomic_uel_writer

_DIFFUSERS_SKIP_PREFIXES = (
    "vae",
    "tokenizer",
    "text_encoder",
    "scheduler",
    "safety_checker",
    "feature_extractor",
)


def _is_skipped_diffusers_path(repo_path: str) -> bool:
    """Return True when a Diffusers repository path belongs to a non-diffusion component."""
    top = repo_path.strip("/").split("/", 1)[0].lower()
    if top in {"vae", "scheduler", "safety_checker", "feature_extractor"}:
        return True
    return top.startswith("tokenizer") or top.startswith("text_encoder")


def _is_relevant_shard_artifact(filename: str) -> bool:
    """Return True for safetensors weight shards, shard index JSON, or component config."""
    lower = filename.lower()
    return (
        lower.endswith(".safetensors")
        or lower.endswith(".safetensors.index.json")
        or lower == "config.json"
    )


def _filter_direct_files(repo_files: list[str], prefix: str) -> list[str]:
    """Select direct safetensors shards, index JSON, and config.json under a prefix."""
    selected: list[str] = []
    for path in repo_files:
        normalized = path.replace("\\", "/").lstrip("/")
        if prefix:
            if not normalized.startswith(prefix):
                continue
            remainder = normalized[len(prefix) :]
        else:
            if _is_skipped_diffusers_path(normalized):
                continue
            remainder = normalized
        if "/" in remainder:
            continue
        if _is_relevant_shard_artifact(remainder):
            selected.append(normalized)
    return sorted(selected)


def _discover_diffusers_component_files(
    repo_id: str,
    revision: str,
    subfolder: str,
    token: str,
) -> list[str]:
    """Discover only the diffusion model component files from a Diffusers repo.

    Selects `transformer/` when present, falling back to `unet/` or top-level
    diffusion shards when no `model_index.json` component directory exists.
    Explicitly excludes VAE, tokenizer, text encoder, scheduler, safety checker,
    and feature extractor files.
    """
    auth_token = token.strip() or None
    rev = revision.strip() or "main"
    clean_subfolder = subfolder.strip().replace("\\", "/").strip("/")

    api = HfApi(token=auth_token)
    repo_files = [
        p.replace("\\", "/").lstrip("/")
        for p in api.list_repo_files(repo_id=repo_id, revision=rev, token=auth_token)
    ]

    if clean_subfolder:
        if _is_skipped_diffusers_path(clean_subfolder):
            raise ValueError(
                f"Subfolder '{clean_subfolder}' is a non-diffusion component and is not supported."
            )
        selected = _filter_direct_files(repo_files, f"{clean_subfolder}/")
        if not any(p.lower().endswith(".safetensors") for p in selected):
            raise FileNotFoundError(
                f"No safetensors shards found under '{clean_subfolder}/' in '{repo_id}'."
            )
        return selected

    component_candidates: list[str] = []
    if "model_index.json" in repo_files:
        index_path = hf_hub_download(
            repo_id=repo_id,
            filename="model_index.json",
            revision=rev,
            token=auth_token,
        )
        with open(index_path, "r", encoding="utf-8") as handle:
            model_index = json.load(handle)
        if isinstance(model_index, dict):
            for preferred in ("transformer", "unet"):
                if preferred in model_index:
                    component_candidates.append(preferred)

    for fallback in ("transformer", "unet"):
        if fallback not in component_candidates:
            component_candidates.append(fallback)

    for component in component_candidates:
        selected = _filter_direct_files(repo_files, f"{component}/")
        if any(p.lower().endswith(".safetensors") for p in selected):
            return selected

    selected = _filter_direct_files(repo_files, "")
    if any(p.lower().endswith(".safetensors") for p in selected):
        return selected

    raise FileNotFoundError(
        f"No diffusion safetensors shards found in Diffusers repository '{repo_id}'."
    )


def _discover_transformers_files(
    repo_id: str,
    revision: str,
    subfolder: str,
    token: str,
) -> list[str]:
    """Discover safetensors shards, index JSON, and config.json from a Transformers repo."""
    auth_token = token.strip() or None
    rev = revision.strip() or "main"
    clean_subfolder = subfolder.strip().replace("\\", "/").strip("/")
    prefix = f"{clean_subfolder}/" if clean_subfolder else ""

    api = HfApi(token=auth_token)
    repo_files = [
        p.replace("\\", "/").lstrip("/")
        for p in api.list_repo_files(repo_id=repo_id, revision=rev, token=auth_token)
    ]

    tokenizer_names = {"tokenizer.json", "tekken.json", "tokenizer.model"}
    selected: list[str] = []
    found_tokenizers: set[str] = set()
    for path in repo_files:
        if prefix:
            if not path.startswith(prefix):
                continue
            remainder = path[len(prefix) :]
        else:
            remainder = path
        if "/" in remainder:
            continue
        low_rem = remainder.lower()
        if _is_relevant_shard_artifact(remainder) or low_rem in tokenizer_names:
            selected.append(path)
            if low_rem in tokenizer_names:
                found_tokenizers.add(low_rem)

    if prefix and len(found_tokenizers) < len(tokenizer_names):
        for fallback_prefix in ("tokenizer/", ""):
            for path in repo_files:
                if fallback_prefix:
                    if not path.startswith(fallback_prefix):
                        continue
                    remainder = path[len(fallback_prefix) :]
                else:
                    remainder = path
                if "/" in remainder:
                    continue
                low_rem = remainder.lower()
                if low_rem in tokenizer_names and low_rem not in found_tokenizers:
                    selected.append(path)
                    found_tokenizers.add(low_rem)

    selected.sort()
    if not any(p.lower().endswith(".safetensors") for p in selected):
        scope = f"'{clean_subfolder}/' in '{repo_id}'" if clean_subfolder else f"'{repo_id}'"
        raise FileNotFoundError(f"No safetensors shards found in {scope}.")
    return selected


def _download_shards_to_dir(
    repo_id: str,
    files: list[str],
    target_dir: str,
    revision: str,
    token: str,
) -> list[str]:
    """Download selected repository files into target_dir with ComfyUI progress reporting."""
    os.makedirs(target_dir, exist_ok=True)
    auth_token = token.strip() or None
    rev = revision.strip() or "main"
    pbar = ProgressBar(max(len(files), 1))
    downloaded: list[str] = []
    for rel_file in files:
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=rel_file,
            revision=rev,
            token=auth_token,
            local_dir=target_dir,
        )
        downloaded.append(local_path)
        pbar.update(1)
    return downloaded


def _locate_shard_root(shard_dir: str, exclude_path: str) -> str:
    """Locate the directory containing safetensors shards inside shard_dir."""
    exclude_norm = os.path.normcase(os.path.realpath(exclude_path))

    def _has_shards(directory: str) -> bool:
        try:
            entries = os.listdir(directory)
        except OSError:
            return False
        for name in entries:
            if not name.lower().endswith(".safetensors"):
                continue
            full = os.path.join(directory, name)
            if os.path.isfile(full) and os.path.normcase(os.path.realpath(full)) != exclude_norm:
                return True
        return False

    if _has_shards(shard_dir):
        return shard_dir

    for preferred in ("transformer", "unet"):
        candidate = os.path.join(shard_dir, preferred)
        if os.path.isdir(candidate) and _has_shards(candidate):
            return candidate

    for root, dirs, _files in os.walk(shard_dir):
        dirs.sort()
        if _has_shards(root):
            return root

    raise FileNotFoundError(f"No safetensors shard files found in '{shard_dir}'.")


def _resolve_ordered_shards(
    shard_root: str,
    exclude_path: str,
) -> tuple[list[str], list[str], dict[str, str] | None]:
    """Return ordered shard paths, auxiliary index files, and optional weight_map."""
    exclude_norm = os.path.normcase(os.path.realpath(exclude_path))
    entries = sorted(os.listdir(shard_root))
    index_files = [
        os.path.join(shard_root, name)
        for name in entries
        if name.lower().endswith(".safetensors.index.json")
        and os.path.isfile(os.path.join(shard_root, name))
    ]

    if index_files:
        index_path = index_files[0]
        with open(index_path, "r", encoding="utf-8") as handle:
            index_data = json.load(handle)
        weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if isinstance(weight_map, dict) and weight_map:
            shard_names = sorted(set(str(v) for v in weight_map.values()))
            shard_paths: list[str] = []
            for shard_name in shard_names:
                full = os.path.abspath(os.path.join(shard_root, shard_name))
                if not os.path.isfile(full):
                    raise FileNotFoundError(
                        f"Shard '{shard_name}' listed in '{os.path.basename(index_path)}' is missing."
                    )
                if os.path.normcase(os.path.realpath(full)) != exclude_norm:
                    shard_paths.append(full)
            if shard_paths:
                return shard_paths, index_files, {
                    str(k): str(v) for k, v in weight_map.items()
                }

    shard_paths = []
    for name in entries:
        if not name.lower().endswith(".safetensors"):
            continue
        full = os.path.abspath(os.path.join(shard_root, name))
        if os.path.isfile(full) and os.path.normcase(os.path.realpath(full)) != exclude_norm:
            shard_paths.append(full)

    if not shard_paths:
        raise FileNotFoundError(f"No safetensors shard files found in '{shard_root}'.")
    return shard_paths, index_files, None


def _merge_shard_metadata(
    handlers: list,
    source_metadata: dict | None = None,
) -> dict[str, str]:
    """Merge string metadata across shards, combining `_quantization_metadata` JSON maps."""
    merged: dict[str, str] = {}
    quant_merged: dict = {}
    quant_layers: dict = {}

    for handler in handlers:
        meta = handler.metadata() or {}
        if not isinstance(meta, dict):
            continue
        for key, value in meta.items():
            if value is None:
                continue
            if key == "_quantization_metadata":
                try:
                    parsed = json.loads(value) if isinstance(value, str) else value
                except (TypeError, ValueError):
                    merged[key] = str(value)
                    continue
                if isinstance(parsed, dict):
                    for qk, qv in parsed.items():
                        if qk == "layers" and isinstance(qv, dict):
                            quant_layers.update(qv)
                        else:
                            quant_merged[qk] = qv
                else:
                    merged[key] = str(value)
            elif key not in merged:
                merged[key] = str(value)

    if quant_merged or quant_layers:
        if quant_layers:
            quant_merged["layers"] = quant_layers
        merged["_quantization_metadata"] = json.dumps(
            quant_merged,
            separators=(",", ":"),
        )

    if source_metadata:
        for key, value in source_metadata.items():
            if value is not None:
                merged[str(key)] = str(value)

    return merged


def _fuse_safetensors_shards(
    shard_dir: str,
    output_path: str,
    *,
    keep_shards: bool,
    source_metadata: dict | None = None,
    embedded_tokenizers: dict[str, str] | None = None,
) -> dict:
    """Fuse safetensors shards byte-exact via UEL streaming into a single safetensors file.

    Preserves all tensor storage dtypes (including low-bit FP8, I8, U8, and BF16)
    without dequantizing or recasting. Intermediate shards are deleted only after
    the atomic output rename completes when `keep_shards=False`.
    """
    if not os.path.isdir(shard_dir):
        raise FileNotFoundError(f"Shard directory does not exist: '{shard_dir}'")

    shard_root = _locate_shard_root(shard_dir, output_path)
    shard_paths, index_files, weight_map = _resolve_ordered_shards(shard_root, output_path)

    total_bytes = sum(os.path.getsize(path) for path in shard_paths)
    prepare_for_large_operation(total_bytes / (1024.0 ** 3))

    tensor_count = 0
    merged_metadata: dict[str, str] = {}
    try:
        with ExitStack() as stack:
            handlers = [
                stack.enter_context(MemoryEfficientSafeOpen(path, low_memory=True))
                for path in shard_paths
            ]
            merged_metadata = _merge_shard_metadata(handlers, source_metadata)

            shard_by_name = {
                os.path.basename(path): handler
                for path, handler in zip(shard_paths, handlers)
            }
            if weight_map is not None:
                write_plan: list[tuple[str, object]] = []
                for key, shard_name in weight_map.items():
                    handler = shard_by_name.get(os.path.basename(shard_name))
                    if handler is not None:
                        write_plan.append((key, handler))
                planned_keys = {k for k, _ in write_plan}
                for handler in handlers:
                    for key in handler.keys():
                        if key not in planned_keys:
                            write_plan.append((key, handler))
                            planned_keys.add(key)
            else:
                write_plan = []
                seen_keys: set[str] = set()
                for handler in handlers:
                    for key in handler.keys():
                        if key not in seen_keys:
                            write_plan.append((key, handler))
                            seen_keys.add(key)

            pbar = ProgressBar(max(len(write_plan), 1))
            embedded_keys: list[str] = []
            with atomic_uel_writer(output_path, metadata=merged_metadata) as writer:
                for key, handler in write_plan:
                    write_preserved_tensor(
                        writer,
                        key,
                        handler,
                        output_key=key,
                        force_raw=True,
                    )
                    tensor_count += 1
                    pbar.update(1)
                for tensor_key, tok_path in (embedded_tokenizers or {}).items():
                    if tensor_key in seen_keys or not os.path.isfile(tok_path):
                        continue
                    with open(tok_path, "rb") as tf:
                        raw_bytes = tf.read()
                    tok_tensor = torch.frombuffer(
                        bytearray(raw_bytes), dtype=torch.uint8
                    )
                    writer.write(tensor_key, tok_tensor.cpu().contiguous())
                    tensor_count += 1
                    embedded_keys.append(tensor_key)
    finally:
        cleanup_after_operation()

    removed_shards = 0
    if not keep_shards:
        output_norm = os.path.normcase(os.path.realpath(output_path))
        for path in (*shard_paths, *index_files):
            if os.path.normcase(os.path.realpath(path)) == output_norm:
                continue
            if os.path.isfile(path):
                os.remove(path)
                removed_shards += 1

    return {
        "output_path": output_path,
        "shard_count": len(shard_paths),
        "tensor_count": tensor_count,
        "kept_shards": keep_shards,
        "removed_shards": removed_shards,
        "metadata_keys": sorted(merged_metadata.keys()),
        "embedded_tokenizers": embedded_keys,
    }


def _execute_shard_download_and_fuse(
    *,
    category: str,
    discover_fn,
    repo_id: str,
    output_filename: str,
    subfolder: str,
    local_shard_dir: str,
    revision: str,
    hf_token: str,
    keep_shards: bool,
) -> tuple[str, str]:
    """Shared execution flow for Diffusers and Transformers shard download and fusion."""
    ensure_model_folder_registered(category)
    output_path, rel_output_name = canonical_model_artifact_path(category, output_filename)

    local_dir = local_shard_dir.strip()
    repo = repo_id.strip()
    staging_dir: str | None = None

    if local_dir:
        shard_dir = os.path.abspath(local_dir)
        source_label = shard_dir
    else:
        if not repo:
            raise ValueError(
                "Provide either a Hugging Face repository ID or a local shard folder."
            )
        files = discover_fn(repo, revision, subfolder, hf_token)
        stem = os.path.splitext(rel_output_name)[0]
        staging_dir, _ = canonical_model_directory_path(category, f"_shards/{stem}")
        _download_shards_to_dir(repo, files, staging_dir, revision, hf_token)
        shard_dir = staging_dir
        source_label = f"{repo} ({revision.strip() or 'main'})"

    embedded_tokenizers: dict[str, str] = {}
    if category == "transformers":
        clean_sub = subfolder.strip().replace("\\", "/").strip("/")
        search_dirs: list[str] = []
        if clean_sub:
            search_dirs.append(os.path.join(shard_dir, clean_sub))
        search_dirs.append(os.path.join(shard_dir, "tokenizer"))
        search_dirs.append(shard_dir)
        tokenizer_specs = (
            ("tokenizer.json", "tokenizer_json"),
            ("tekken.json", "tekken_model"),
            ("tokenizer.model", "spiece_model"),
        )
        for search_dir in search_dirs:
            if not os.path.isdir(search_dir):
                continue
            try:
                entries = {
                    entry.lower(): os.path.join(search_dir, entry)
                    for entry in os.listdir(search_dir)
                    if os.path.isfile(os.path.join(search_dir, entry))
                }
            except OSError:
                continue
            for fname, tensor_key in tokenizer_specs:
                if tensor_key not in embedded_tokenizers and fname in entries:
                    embedded_tokenizers[tensor_key] = entries[fname]

    summary = _fuse_safetensors_shards(
        shard_dir,
        output_path,
        keep_shards=keep_shards,
        source_metadata={
            "modelutils_source_repo": repo,
            "modelutils_source_category": category,
        }
        if repo
        else {"modelutils_source_category": category},
        embedded_tokenizers=embedded_tokenizers,
    )

    if staging_dir and not keep_shards and os.path.isdir(staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)

    embedded_keys = summary.get("embedded_tokenizers", [])
    tokenizer_note = (
        f" Embedded tokenizer(s): {', '.join(embedded_keys)}."
        if embedded_keys
        else ""
    )
    status_report = (
        f"Fused {summary['shard_count']} shard(s) ({summary['tensor_count']} tensors) "
        f"from {source_label} into {rel_output_name} "
        f"(kept_shards={keep_shards}).{tokenizer_note}"
    )
    return output_path, status_report


class DiffusersShardDownloadAndFuse(io.ComfyNode):
    """Download Diffusers diffusion shards and fuse them into one safetensors file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="DiffusersShardDownloadAndFuse",
            display_name="Diffusers Shard Download & Fuse",
            category="ModelUtils/Conversion",
            description=(
                "Downloads the diffusion model shards from a Hugging Face Diffusers "
                "repository (skipping VAE, tokenizer, text encoder, and scheduler files) "
                "or reads an existing local shard folder, and fuses them into a single "
                "safetensors file under models/diffusers."
            ),
            is_output_node=True,
            inputs=[
                io.String.Input(
                    "repo_id",
                    default="",
                    tooltip=(
                        "Hugging Face repository ID to download from, such as "
                        "owner/model-name. Leave blank when fusing shards that are "
                        "already saved in local_shard_dir."
                    ),
                ),
                io.String.Input(
                    "output_filename",
                    default="fused_diffusers_model",
                    tooltip=(
                        "Name for the fused safetensors file saved inside "
                        "models/diffusers. Subfolders like my_model/weights are "
                        "allowed; the .safetensors extension is added automatically."
                    ),
                ),
                io.String.Input(
                    "subfolder",
                    default="",
                    tooltip=(
                        "Optional repository subfolder containing the diffusion shards. "
                        "Leave blank to automatically pick transformer/ or unet/ from "
                        "the repository."
                    ),
                ),
                io.String.Input(
                    "local_shard_dir",
                    default="",
                    tooltip=(
                        "Optional path to a local folder that already contains the "
                        "safetensors shards. When set, skips downloading and fuses "
                        "directly from this folder."
                    ),
                ),
                io.String.Input(
                    "revision",
                    default="main",
                    advanced=True,
                    tooltip=(
                        "Branch, tag, or commit revision to download from Hugging Face. "
                        "Defaults to main."
                    ),
                ),
                io.String.Input(
                    "hf_token",
                    default="",
                    advanced=True,
                    tooltip=(
                        "Optional Hugging Face access token for gated or private "
                        "repositories. Leave blank for public models or cached login."
                    ),
                ),
                io.Boolean.Input(
                    "keep_shards",
                    default=False,
                    advanced=True,
                    tooltip=(
                        "Keep the downloaded or intermediate shard files after fusion "
                        "succeeds. Disable (default) to remove intermediate shards and "
                        "save disk space."
                    ),
                ),
            ],
            outputs=[
                io.AnyType.Output(
                    id="output_path",
                    display_name="output_path",
                    tooltip=(
                        "Full path to the fused safetensors file saved under "
                        "models/diffusers."
                    ),
                ),
                io.String.Output(
                    id="status_report",
                    display_name="status_report",
                    tooltip=(
                        "Summary of how many shards and weights were fused and where "
                        "the output file was written."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        repo_id: str,
        output_filename: str,
        subfolder: str = "",
        local_shard_dir: str = "",
        revision: str = "main",
        hf_token: str = "",
        keep_shards: bool = False,
    ) -> io.NodeOutput:
        output_path, status_report = _execute_shard_download_and_fuse(
            category="diffusers",
            discover_fn=_discover_diffusers_component_files,
            repo_id=repo_id,
            output_filename=output_filename,
            subfolder=subfolder,
            local_shard_dir=local_shard_dir,
            revision=revision,
            hf_token=hf_token,
            keep_shards=keep_shards,
        )
        return io.NodeOutput(output_path, status_report)


class TransformersShardDownloadAndFuse(io.ComfyNode):
    """Download Transformers shards and fuse them into one safetensors file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="TransformersShardDownloadAndFuse",
            display_name="Transformers Shard Download & Fuse",
            category="ModelUtils/Conversion",
            description=(
                "Downloads sharded weights from a Hugging Face Transformers repository "
                "or reads an existing local shard folder, and fuses them into a single "
                "safetensors file under models/transformers."
            ),
            is_output_node=True,
            inputs=[
                io.String.Input(
                    "repo_id",
                    default="",
                    tooltip=(
                        "Hugging Face repository ID to download from, such as "
                        "owner/encoder-name. Leave blank when fusing shards that are "
                        "already saved in local_shard_dir."
                    ),
                ),
                io.String.Input(
                    "output_filename",
                    default="fused_transformer",
                    tooltip=(
                        "Name for the fused safetensors file saved inside "
                        "models/transformers. Subfolders like my_encoder/weights are "
                        "allowed; the .safetensors extension is added automatically."
                    ),
                ),
                io.String.Input(
                    "subfolder",
                    default="",
                    tooltip=(
                        "Optional repository subfolder containing the sharded weights. "
                        "Leave blank to download shards from the repository root."
                    ),
                ),
                io.String.Input(
                    "local_shard_dir",
                    default="",
                    tooltip=(
                        "Optional path to a local folder that already contains the "
                        "safetensors shards. When set, skips downloading and fuses "
                        "directly from this folder."
                    ),
                ),
                io.String.Input(
                    "revision",
                    default="main",
                    advanced=True,
                    tooltip=(
                        "Branch, tag, or commit revision to download from Hugging Face. "
                        "Defaults to main."
                    ),
                ),
                io.String.Input(
                    "hf_token",
                    default="",
                    advanced=True,
                    tooltip=(
                        "Optional Hugging Face access token for gated or private "
                        "repositories. Leave blank for public models or cached login."
                    ),
                ),
                io.Boolean.Input(
                    "keep_shards",
                    default=False,
                    advanced=True,
                    tooltip=(
                        "Keep the downloaded or intermediate shard files after fusion "
                        "succeeds. Disable (default) to remove intermediate shards and "
                        "save disk space."
                    ),
                ),
            ],
            outputs=[
                io.AnyType.Output(
                    id="output_path",
                    display_name="output_path",
                    tooltip=(
                        "Full path to the fused safetensors file saved under "
                        "models/transformers."
                    ),
                ),
                io.String.Output(
                    id="status_report",
                    display_name="status_report",
                    tooltip=(
                        "Summary of how many shards and weights were fused and where "
                        "the output file was written."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        repo_id: str,
        output_filename: str,
        subfolder: str = "",
        local_shard_dir: str = "",
        revision: str = "main",
        hf_token: str = "",
        keep_shards: bool = False,
    ) -> io.NodeOutput:
        output_path, status_report = _execute_shard_download_and_fuse(
            category="transformers",
            discover_fn=_discover_transformers_files,
            repo_id=repo_id,
            output_filename=output_filename,
            subfolder=subfolder,
            local_shard_dir=local_shard_dir,
            revision=revision,
            hf_token=hf_token,
            keep_shards=keep_shards,
        )
        return io.NodeOutput(output_path, status_report)
