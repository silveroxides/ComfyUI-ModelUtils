import importlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "modelutils_merger_filter_tests"


def _module(name):
    if PACKAGE_NAME not in sys.modules:
        package = types.ModuleType(PACKAGE_NAME)
        package.__path__ = [str(REPO_ROOT)]
        sys.modules[PACKAGE_NAME] = package
    return importlib.import_module(f"{PACKAGE_NAME}.{name}")


@pytest.fixture(scope="module")
def modules():
    return _module("nodes.merger"), _module("nodes.merger_ops")


def _params(name, *, patterns="", include=False, discard="", glob=False):
    return {
        "mismatch_mode": "skip", "alignment_mode": "pad/crop", "alpha": 0.5,
        "beta": 0.0, "gamma": 0.5, "delta": 2.0, "epsilon": 0.01,
        "zeta": 0.0, "seed": 0, "output_filename": name, "save_dtype": "fp32",
        "override_dtype": True, "device": "cpu", "dtype": torch.float32,
        "exclude_patterns": patterns, "include_mode": include,
        "discard_patterns": discard, "glob_patterns": glob, "lazy_load": True,
        "force_clear_cache": False,
    }


def _run(monkeypatch, tmp_path, merger, operations, params):
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    save_file({"match.weight": torch.tensor([2.0]), "other.weight": torch.tensor([4.0])}, paths["a"])
    save_file({"match.weight": torch.tensor([6.0]), "other.weight": torch.tensor([8.0])}, paths["b"])
    monkeypatch.setattr(merger.folder_paths, "get_full_path", lambda _kind, name: paths.get(name))
    monkeypatch.setattr(merger.folder_paths, "get_folder_paths", lambda _kind: [str(tmp_path)])
    monkeypatch.setattr(merger.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(merger, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(merger, "cleanup_after_operation", lambda: None)
    params.update({"model_a": "a", "model_b": "b"})
    merger.MergerLogic.execute_merge({"model_a": "a", "model_b": "b"}, "Weight-Sum", operations.TWO_MODEL_MODES, params, "checkpoints")
    return load_file(str(tmp_path / "checkpoints" / f"{params['output_filename']}.safetensors"))


def test_include_filter_controls_preflight_and_streaming(monkeypatch, tmp_path, modules):
    merger, operations = modules
    selected = _run(monkeypatch, tmp_path, merger, operations, _params("selected", patterns="match", include=True))
    assert selected["match.weight"].item() == 4.0
    assert selected["other.weight"].item() == 4.0

    empty = _run(monkeypatch, tmp_path, merger, operations, _params("empty", include=True))
    assert empty["match.weight"].item() == 2.0
    assert empty["other.weight"].item() == 4.0

    discarded = _run(monkeypatch, tmp_path, merger, operations, _params("discarded", patterns="match", include=True, discard="match"))
    assert "match.weight" not in discarded
    assert discarded["other.weight"].item() == 4.0

    globbed = _run(monkeypatch, tmp_path, merger, operations, _params("globbed", patterns="*.weight", include=True, glob=True))
    assert globbed["match.weight"].item() == 4.0
    assert globbed["other.weight"].item() == 6.0


def test_layer_parameters_apply_per_layer_without_leakage(monkeypatch, tmp_path, modules):
    merger, operations = modules

    def resolve(_payload, operation, layers, defaults, *, node_name):
        assert operation == "merge:Weight-Sum"
        assert node_name == "checkpoints Weight-Sum merger"
        assert set(layers) == {"match.weight", "other.weight"}
        assert defaults["alpha"] == 0.5
        return {"match.weight": {"alpha": 0.0}, "other.weight": {"alpha": 1.0}}

    monkeypatch.setattr(merger, "resolve_layer_parameters", resolve)
    result = _run(monkeypatch, tmp_path, merger, operations, _params("per_layer"))
    assert result["match.weight"].item() == 2.0
    assert result["other.weight"].item() == 8.0


def test_parsed_layer_parameters_change_only_matching_output(monkeypatch, tmp_path, modules):
    merger, operations = modules
    layer_parameters = _module("nodes.layer_parameters")
    params = _params("parsed")
    params["layer_parameters"] = layer_parameters.parse_rules("(match\\.weight) alpha:0\n")
    result = _run(monkeypatch, tmp_path, merger, operations, params)
    assert result["match.weight"].item() == 2.0
    assert result["other.weight"].item() == 6.0


def test_layer_parameter_failure_precedes_writer_and_streaming(monkeypatch, tmp_path, modules):
    merger, operations = modules
    monkeypatch.setattr(
        merger,
        "resolve_layer_parameters",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("unmatched rule line 1")),
    )
    params = _params("must_not_exist")
    with pytest.raises(ValueError, match="unmatched rule"):
        _run(monkeypatch, tmp_path, merger, operations, params)
    assert not (tmp_path / "checkpoints" / "must_not_exist.safetensors").exists()


def test_lora_factor_group_uses_one_normalized_layer_name(monkeypatch, tmp_path, modules):
    merger, operations = modules
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    tensors = {
        "diffusion_model.layer.lora_A.weight": torch.tensor([[1.0, 0.0]]),
        "diffusion_model.layer.lora_B.weight": torch.tensor([[1.0], [2.0]]),
    }
    save_file({**tensors, "diffusion_model.layer.alpha": torch.tensor(1.0)}, paths["a"])
    save_file(tensors, paths["b"])
    monkeypatch.setattr(merger.folder_paths, "get_full_path", lambda _kind, name: paths.get(name))
    monkeypatch.setattr(merger.folder_paths, "get_folder_paths", lambda _kind: [str(tmp_path)])
    monkeypatch.setattr(merger.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(merger, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(merger, "cleanup_after_operation", lambda: None)
    params = _params("lora_group")
    params.update({"model_a": "a", "model_b": "b", "layer_parameters": _module("nodes.layer_parameters").parse_rules("(diffusion_model\\.layer) alpha:0\n")})
    merger.MergerLogic.execute_merge({"model_a": "a", "model_b": "b"}, "Weight-Sum", operations.TWO_MODEL_MODES, params, "loras")
    result = load_file(str(tmp_path / "loras" / "lora_group.safetensors"))
    assert "diffusion_model.layer.lora_A.weight" in result
    assert "diffusion_model.layer.lora_B.weight" in result
    assert not any(key.endswith(".alpha") for key in result)


def test_diffusion_merge_decodes_tensorwise_quantization_and_drops_sidecars(
    monkeypatch, tmp_path, modules,
):
    merger, operations = modules
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    quant = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
    save_file({
        "model.diffusion_model.quant.weight": torch.tensor([1, 2], dtype=torch.int8),
        "model.diffusion_model.quant.weight_scale": torch.tensor(2.0),
        "model.diffusion_model.quant.comfy_quant": quant,
        "dense.weight": torch.tensor([2.0, 4.0]),
    }, paths["a"])
    save_file({
        "model.diffusion_model.quant.weight": torch.tensor([3, 6], dtype=torch.int8),
        "model.diffusion_model.quant.weight_scale": torch.tensor(2.0),
        "model.diffusion_model.quant.comfy_quant": quant,
        "dense.weight": torch.tensor([6.0, 8.0]),
    }, paths["b"])

    monkeypatch.setattr(merger.folder_paths, "get_full_path", lambda _kind, name: paths.get(name))
    monkeypatch.setattr(merger.folder_paths, "get_folder_paths", lambda _kind: [str(tmp_path)])
    monkeypatch.setattr(merger.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(merger, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(merger, "cleanup_after_operation", lambda: None)
    params = _params("quantized_merge")
    params.update({"model_a": "a", "model_b": "b"})

    merger.MergerLogic.execute_merge(
        {"model_a": "a", "model_b": "b"}, "Weight-Sum",
        operations.TWO_MODEL_MODES, params, "diffusion_models",
    )

    output_path = tmp_path / "diffusion_models" / "quantized_merge.safetensors"
    result = load_file(str(output_path))
    key = "quant.weight"
    assert set(result) == {key, "dense.weight"}
    assert result[key].tolist() == pytest.approx([4.0, 8.0])
    assert result[key].dtype == torch.float32
    assert result["dense.weight"].tolist() == pytest.approx([4.0, 6.0])
    with safe_open(str(output_path), framework="pt", device="cpu") as output:
        metadata = output.metadata()
    assert metadata in (None, {})


@pytest.mark.parametrize("prefixed_input", ["a", "b"])
def test_diffusion_merge_matches_prefixed_and_bare_models(monkeypatch, tmp_path, modules, prefixed_input):
    merger, operations = modules
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    for name in ("a", "b"):
        key = f"{'model.diffusion_model.' if name == prefixed_input else ''}layer.weight"
        if name == prefixed_input:
            stem = key[:-len(".weight")]
            save_file({
                key: torch.tensor([1, 2], dtype=torch.int8),
                f"{stem}.weight_scale": torch.tensor(2.0),
                f"{stem}.comfy_quant": torch.tensor(
                    list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8
                ),
            }, paths[name])
        else:
            save_file({key: torch.tensor([4.0, 8.0])}, paths[name])
    monkeypatch.setattr(merger.folder_paths, "get_full_path", lambda _kind, name: paths.get(name))
    monkeypatch.setattr(merger.folder_paths, "get_folder_paths", lambda _kind: [str(tmp_path)])
    monkeypatch.setattr(merger.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(merger, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(merger, "cleanup_after_operation", lambda: None)
    params = _params("mixed_prefix_merge")
    params.update({"model_a": "a", "model_b": "b"})
    merger.MergerLogic.execute_merge(
        {"model_a": "a", "model_b": "b"}, "Weight-Sum",
        operations.TWO_MODEL_MODES, params, "diffusion_models",
    )
    output = load_file(str(tmp_path / "diffusion_models" / "mixed_prefix_merge.safetensors"))
    assert list(output) == ["layer.weight"]
    torch.testing.assert_close(output["layer.weight"], torch.tensor([3.0, 6.0]))


def test_three_diffusion_models_match_across_prefixes(monkeypatch, tmp_path, modules):
    merger, operations = modules
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b", "c")}
    save_file({"layer.weight": torch.tensor([1.0, 1.0])}, paths["a"])
    save_file({"model.diffusion_model.layer.weight": torch.tensor([4.0, 4.0])}, paths["b"])
    save_file({"layer.weight": torch.tensor([2.0, 2.0])}, paths["c"])
    monkeypatch.setattr(merger.folder_paths, "get_full_path", lambda _kind, name: paths.get(name))
    monkeypatch.setattr(merger.folder_paths, "get_folder_paths", lambda _kind: [str(tmp_path)])
    monkeypatch.setattr(merger.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(merger, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(merger, "cleanup_after_operation", lambda: None)
    params = _params("three_prefix_merge")
    params.update({"model_a": "a", "model_b": "b", "model_c": "c"})
    merger.MergerLogic.execute_merge(
        {"model_a": "a", "model_b": "b", "model_c": "c"}, "Add-Difference",
        operations.THREE_MODEL_MODES, params, "diffusion_models",
    )
    output = load_file(str(tmp_path / "diffusion_models" / "three_prefix_merge.safetensors"))
    assert list(output) == ["layer.weight"]
    torch.testing.assert_close(output["layer.weight"], torch.tensor([2.0, 2.0]))


@pytest.mark.parametrize(
    ("model_type", "stem"),
    [
        ("text_encoders", "model.layers.0.self_attn.q_proj"),
        ("checkpoints", "model.diffusion_model.quant"),
        ("embeddings", "emb.quant"),
    ],
)
def test_non_diffusion_merge_decodes_quantized_and_preserves_keys(
    monkeypatch, tmp_path, modules, model_type, stem,
):
    merger, operations = modules
    paths = {name: str(tmp_path / f"{model_type}_{name}.safetensors") for name in ("a", "b")}
    quant = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
    save_file({
        f"{stem}.weight": torch.tensor([1, 2], dtype=torch.int8),
        f"{stem}.weight_scale": torch.tensor(2.0),
        f"{stem}.comfy_quant": quant,
        "dense.weight": torch.tensor([2.0, 4.0]),
    }, paths["a"], metadata={"_quantization_metadata": json.dumps({"layers": {stem: {"format": "int8_tensorwise"}}})})
    save_file({
        f"{stem}.weight": torch.tensor([3, 6], dtype=torch.int8),
        f"{stem}.weight_scale": torch.tensor(2.0),
        f"{stem}.comfy_quant": quant,
        "dense.weight": torch.tensor([6.0, 8.0]),
    }, paths["b"])

    monkeypatch.setattr(merger.folder_paths, "get_full_path", lambda _kind, name: paths.get(name))
    monkeypatch.setattr(merger.folder_paths, "get_folder_paths", lambda _kind: [str(tmp_path)])
    monkeypatch.setattr(merger.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(merger, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(merger, "cleanup_after_operation", lambda: None)
    params = _params(f"quantized_{model_type}_merge")
    params.update({"model_a": "a", "model_b": "b"})

    merger.MergerLogic.execute_merge(
        {"model_a": "a", "model_b": "b"}, "Weight-Sum",
        operations.TWO_MODEL_MODES, params, model_type,
    )

    output_path = tmp_path / model_type / f"quantized_{model_type}_merge.safetensors"
    result = load_file(str(output_path))
    key = f"{stem}.weight"
    assert set(result) == {key, "dense.weight"}
    assert result[key].tolist() == pytest.approx([4.0, 8.0])
    assert result[key].dtype == torch.float32
    assert result["dense.weight"].tolist() == pytest.approx([4.0, 6.0])
    with safe_open(str(output_path), framework="pt", device="cpu") as output:
        metadata = output.metadata()
    assert metadata in (None, {})


def test_prunekeys_include_mode_and_uel_streaming(monkeypatch, tmp_path):
    prunekeys = _module("nodes.prunekeys")
    for cls in (
        prunekeys.ModelPruneKeys,
        prunekeys.TextEncoderPruneKeys,
        prunekeys.LoRAPruneKeys,
        prunekeys.CheckpointPruneKeys,
        prunekeys.EmbeddingPruneKeys,
    ):
        schema = cls.define_schema()
        assert schema.inputs[-1].id == "include_mode"
        assert schema.inputs[-1].default is False

    src = tmp_path / "source.safetensors"
    save_file(
        {
            "layers.0.attn.weight": torch.tensor([1.0, 2.0]),
            "layers.0.ffn.weight": torch.tensor([3.0, 4.0]),
            "layers.1.attn.weight": torch.tensor([5.0, 6.0]),
        },
        str(src),
        metadata={"author": "test"},
    )
    monkeypatch.setattr(prunekeys.folder_paths, "get_full_path_or_raise", lambda _kind, _name: str(src))
    monkeypatch.setattr(prunekeys.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(prunekeys, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(prunekeys, "cleanup_after_operation", lambda: None)

    # Default include_mode=False removes matching keys
    rel_removed = prunekeys.ModelPruneKeys.execute(
        diffusionmodel_name="source.safetensors",
        keys_to_prune="attn",
        use_regex=False,
        output_filename="removed_attn",
        include_mode=False,
    ).result[0]
    removed_tensors = load_file(str(tmp_path / "diffusion_models" / rel_removed))
    assert set(removed_tensors) == {"layers.0.ffn.weight"}

    # include_mode=True keeps only matching keys
    rel_kept = prunekeys.ModelPruneKeys.execute(
        diffusionmodel_name="source.safetensors",
        keys_to_prune=r"^layers\.\d+\.attn\.",
        use_regex=True,
        output_filename="kept_attn",
        include_mode=True,
    ).result[0]
    kept_tensors = load_file(str(tmp_path / "diffusion_models" / rel_kept))
    assert set(kept_tensors) == {"layers.0.attn.weight", "layers.1.attn.weight"}


def test_chunked_generic_merge_matches_unchunked(monkeypatch, tmp_path, modules):
    merger, operations = modules
    torch.manual_seed(11)
    paths = {name: str(tmp_path / f"chunk_{name}.safetensors") for name in ("a", "b")}
    save_file({"embed_tokens.weight": torch.randn(17, 6)}, paths["a"])
    save_file({"embed_tokens.weight": torch.randn(17, 6)}, paths["b"])
    monkeypatch.setattr(merger.folder_paths, "get_full_path", lambda _kind, name: paths.get(name))
    monkeypatch.setattr(merger.folder_paths, "get_folder_paths", lambda _kind: [str(tmp_path)])
    monkeypatch.setattr(merger.folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(merger, "prepare_for_large_operation", lambda *args: None)
    monkeypatch.setattr(merger, "cleanup_after_operation", lambda: None)

    params_full = _params("chunk_full")
    params_full.update({"model_a": "a", "model_b": "b"})
    merger.MergerLogic.execute_merge(
        {"model_a": "a", "model_b": "b"}, "Weight-Sum",
        operations.TWO_MODEL_MODES, params_full, "text_encoders",
    )

    monkeypatch.setattr(merger, "_MERGER_CHUNK_ELEMENTS", 18)
    params_chunked = _params("chunk_split")
    params_chunked.update({"model_a": "a", "model_b": "b"})
    merger.MergerLogic.execute_merge(
        {"model_a": "a", "model_b": "b"}, "Weight-Sum",
        operations.TWO_MODEL_MODES, params_chunked, "text_encoders",
    )

    full = load_file(str(tmp_path / "text_encoders" / "chunk_full.safetensors"))
    chunked = load_file(str(tmp_path / "text_encoders" / "chunk_split.safetensors"))
    torch.testing.assert_close(chunked["embed_tokens.weight"], full["embed_tokens.weight"])
