import os

import folder_paths


CANONICAL_MODEL_CATEGORIES = frozenset(
    {
        "checkpoints",
        "diffusion_models",
        "text_encoders",
        "loras",
        "embeddings",
        "vae",
        "diffusers",
        "transformers",
    }
)


def ensure_model_folder_registered(
    category: str,
    extensions: set[str] | None = None,
) -> str:
    """Create and register a canonical model folder without overwriting user paths."""
    if category not in CANONICAL_MODEL_CATEGORIES:
        raise ValueError(f"Unsupported model artifact category: {category}")

    folder = os.path.abspath(os.path.join(folder_paths.models_dir, category))
    os.makedirs(folder, exist_ok=True)
    target_norm = os.path.normcase(os.path.realpath(folder))

    existing = folder_paths.folder_names_and_paths.get(category)
    if existing is None:
        ext_set = (
            set(extensions)
            if extensions is not None
            else set(
                getattr(
                    folder_paths,
                    "supported_pt_extensions",
                    {".safetensors", ".pt", ".pth", ".bin", ".ckpt"},
                )
            )
        )
        folder_paths.folder_names_and_paths[category] = ([folder], ext_set)
        return folder

    existing_paths, existing_exts = existing
    existing_norms = {
        os.path.normcase(os.path.realpath(path)) for path in existing_paths
    }
    if target_norm not in existing_norms:
        if hasattr(folder_paths, "add_model_folder_path"):
            folder_paths.add_model_folder_path(category, folder)
        else:
            existing_paths.append(folder)
    if extensions is not None:
        existing_exts.update(extensions)
    return folder


def canonical_model_directory_path(
    category: str,
    output_dirname: str,
) -> tuple[str, str]:
    """Return a canonical subdirectory path and category-relative directory name."""
    if category not in CANONICAL_MODEL_CATEGORIES:
        raise ValueError(f"Unsupported model artifact category: {category}")

    raw_name = output_dirname.strip().replace("\\", "/")
    if not raw_name:
        raise ValueError("Output directory name must not be empty.")
    if raw_name.startswith("/") or os.path.isabs(raw_name):
        raise ValueError("Output directory name must be relative to its model category.")

    relative_dir = raw_name.strip("/")
    if not relative_dir:
        raise ValueError("Output directory name must not be empty.")

    category_root = os.path.abspath(os.path.join(folder_paths.models_dir, category))
    output_dir = os.path.abspath(
        os.path.join(category_root, *relative_dir.split("/"))
    )
    if (
        os.path.commonpath((category_root, output_dir)) != category_root
        or output_dir == category_root
    ):
        raise ValueError(
            "Output directory must stay strictly inside its model category directory."
        )

    os.makedirs(output_dir, exist_ok=True)
    rel_name = os.path.relpath(output_dir, category_root).replace(os.sep, "/")
    return output_dir, rel_name


def _category_roots(category: str) -> list[str]:
    """Return registered search roots for a canonical model category."""
    ensure_model_folder_registered(category)
    if hasattr(folder_paths, "get_folder_paths"):
        try:
            roots = list(folder_paths.get_folder_paths(category))
        except KeyError:
            roots = []
    else:
        entry = folder_paths.folder_names_and_paths.get(category)
        roots = list(entry[0]) if entry is not None else []
    if not roots:
        roots = [os.path.abspath(os.path.join(folder_paths.models_dir, category))]
    return roots


def _scan_safetensors_in_category(category: str) -> list[str]:
    """Scan all configured folders for a category and return sorted relative safetensors paths."""
    found: set[str] = set()
    for root in _category_roots(category):
        if not os.path.isdir(root):
            continue
        root_abs = os.path.abspath(root)
        for dirpath, _dirnames, filenames in os.walk(root_abs):
            for filename in filenames:
                if not filename.lower().endswith(".safetensors"):
                    continue
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(full_path, root_abs).replace(os.sep, "/")
                found.add(rel_path)
    return sorted(found)


def list_dual_folder_models(
    primary_category: str,
    secondary_category: str,
) -> list[str]:
    """List safetensors from primary and secondary categories, prefixing secondary items."""
    primary_items = _scan_safetensors_in_category(primary_category)
    secondary_items = [
        f"{secondary_category}/{item}"
        for item in _scan_safetensors_in_category(secondary_category)
    ]
    combined: list[str] = []
    seen: set[str] = set()
    for item in (*primary_items, *secondary_items):
        if item not in seen:
            seen.add(item)
            combined.append(item)
    return combined


def _existing_category_roots(category: str) -> list[str]:
    """Return existing search roots for a category without creating folders or mutating folder_paths."""
    roots: list[str] = []
    if hasattr(folder_paths, "get_folder_paths"):
        try:
            roots.extend(folder_paths.get_folder_paths(category))
        except KeyError:
            pass
    else:
        entry = folder_paths.folder_names_and_paths.get(category)
        if entry is not None:
            roots.extend(entry[0])

    canonical_root = os.path.abspath(os.path.join(folder_paths.models_dir, category))
    roots.append(canonical_root)

    existing: list[str] = []
    seen: set[str] = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        norm = os.path.normcase(os.path.realpath(root))
        if norm not in seen:
            seen.add(norm)
            existing.append(os.path.abspath(root))
    return existing


def _scan_gguf_in_category(category: str) -> list[str]:
    """Scan existing folders for a category and return sorted relative .gguf paths."""
    found: set[str] = set()
    for root in _existing_category_roots(category):
        root_abs = os.path.abspath(root)
        for dirpath, _dirnames, filenames in os.walk(root_abs):
            for filename in filenames:
                if not filename.lower().endswith(".gguf"):
                    continue
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(full_path, root_abs).replace(os.sep, "/")
                found.add(rel_path)
    return sorted(found)


def list_gguf_models(categories: tuple[str, ...] | list[str]) -> list[str]:
    """List .gguf files across existing model categories, prefixed with '<category>/'."""
    combined: list[str] = []
    seen: set[str] = set()
    for category in categories:
        for rel_path in _scan_gguf_in_category(category):
            entry = f"{category}/{rel_path}"
            if entry not in seen:
                seen.add(entry)
                combined.append(entry)
    return combined


def resolve_gguf_model(
    selection: str,
    categories: tuple[str, ...] | list[str],
) -> str:
    """Resolve a '<category>/<relative>.gguf' selection to an existing file with strict root containment."""
    normalized = selection.strip().replace("\\", "/")
    if not normalized:
        raise ValueError("GGUF model selection must not be empty.")
    if normalized.startswith("/") or os.path.isabs(normalized):
        raise ValueError("GGUF model selection must be a relative path.")

    target_category, sep, relative_name = normalized.partition("/")
    if not sep or target_category not in categories:
        raise ValueError(
            f"GGUF model selection must start with a supported category prefix: {selection}"
        )
    if (
        not relative_name
        or relative_name.startswith("/")
        or os.path.isabs(relative_name)
    ):
        raise ValueError("GGUF model selection must be relative to its model category.")
    if not relative_name.lower().endswith(".gguf"):
        raise ValueError(f"GGUF model selection must point to a .gguf file: {selection}")

    roots = _existing_category_roots(target_category)
    any_contained = False
    for root in roots:
        root_real = os.path.realpath(root)
        candidate = os.path.realpath(
            os.path.join(root_real, *relative_name.split("/"))
        )
        try:
            contained = (
                os.path.commonpath((root_real, candidate)) == root_real
                and candidate != root_real
            )
        except ValueError:
            contained = False
        if not contained:
            continue
        any_contained = True
        if os.path.isfile(candidate):
            return candidate

    if not any_contained and roots:
        raise ValueError(
            "GGUF model selection must stay inside its model category directory."
        )
    raise FileNotFoundError(f"GGUF model file not found: {selection}")


def resolve_dual_folder_model(
    selection: str,
    primary_category: str,
    secondary_category: str,
) -> str:
    """Resolve a dual-folder model selection to an existing file with strict root containment."""
    normalized = selection.strip().replace("\\", "/")
    if not normalized:
        raise ValueError("Model selection must not be empty.")
    if normalized.startswith("/") or os.path.isabs(normalized):
        raise ValueError("Model selection must be a relative path.")

    secondary_prefix = f"{secondary_category}/"
    if normalized.startswith(secondary_prefix):
        target_category = secondary_category
        relative_name = normalized[len(secondary_prefix) :]
    else:
        target_category = primary_category
        relative_name = normalized

    if not relative_name or relative_name.startswith("/") or os.path.isabs(relative_name):
        raise ValueError("Model selection must be relative to its model category.")

    roots = _category_roots(target_category)
    any_contained = False
    for root in roots:
        root_real = os.path.realpath(root)
        candidate = os.path.realpath(
            os.path.join(root_real, *relative_name.split("/"))
        )
        try:
            contained = (
                os.path.commonpath((root_real, candidate)) == root_real
                and candidate != root_real
            )
        except ValueError:
            contained = False
        if not contained:
            continue
        any_contained = True
        if os.path.isfile(candidate):
            return candidate

    if not any_contained:
        raise ValueError(
            "Model selection must stay strictly inside its model category directory."
        )
    raise FileNotFoundError(
        f"Model file '{selection}' was not found in category '{target_category}'."
    )


def canonical_model_artifact_path(category: str, output_filename: str) -> tuple[str, str]:
    """Return the canonical write path and category-relative loader value."""
    if category not in CANONICAL_MODEL_CATEGORIES:
        raise ValueError(f"Unsupported model artifact category: {category}")

    relative_name = output_filename.strip().replace("\\", "/")
    if not relative_name:
        raise ValueError("Output filename must not be empty.")
    if relative_name.startswith("/") or os.path.isabs(relative_name):
        raise ValueError("Output filename must be relative to its model category.")
    while relative_name.lower().endswith(".safetensors"):
        relative_name = relative_name[:-12]
    if not relative_name:
        raise ValueError("Output filename must include a name before its extension.")
    relative_name = f"{relative_name}.safetensors"

    category_root = os.path.abspath(os.path.join(folder_paths.models_dir, category))
    output_path = os.path.abspath(
        os.path.join(category_root, *relative_name.split("/"))
    )
    if os.path.commonpath((category_root, output_path)) != category_root:
        raise ValueError("Output filename must stay inside its model category directory.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_name = os.path.relpath(output_path, category_root).replace(os.sep, "/")
    return output_path, output_name
