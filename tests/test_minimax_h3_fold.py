import importlib
from pathlib import Path
import sys
import types

import pytest
from safetensors.torch import load_file, save_file
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "modelutils_minimax_fold_tests"


def _load_module(name: str):
    if PACKAGE_NAME not in sys.modules:
        package = types.ModuleType(PACKAGE_NAME)
        package.__path__ = [str(REPO_ROOT)]
        sys.modules[PACKAGE_NAME] = package
    return importlib.import_module(f"{PACKAGE_NAME}.{name}")


@pytest.fixture(scope="module")
def folder_module():
    return _load_module("nodes.minimax_h3_fold")


def _make_h3_checkpoint(prefix: str = "") -> dict[str, torch.Tensor]:
    return {
        f"{prefix}time_embedder.proj_in.weight": torch.eye(16, dtype=torch.float32),
        f"{prefix}time_embedder.proj_in.bias": torch.zeros(16, dtype=torch.float32),
        f"{prefix}time_embedder.proj_out.weight": torch.ones((2688, 16), dtype=torch.float32) * 0.01,
        f"{prefix}time_embedder.proj_out.bias": torch.zeros(2688, dtype=torch.float32),
        f"{prefix}blocks.0.adaln_proj.linear.weight": torch.ones((128, 2688), dtype=torch.float32),
        f"{prefix}blocks.0.adaln_proj.linear.bias": torch.zeros(128, dtype=torch.float32),
        f"{prefix}blocks.1.adaln_proj.linear.weight": torch.ones((128, 2688), dtype=torch.float32) * 2.0,
        f"{prefix}blocks.1.adaln_proj.linear.bias": torch.zeros(128, dtype=torch.float32),
        f"{prefix}blocks.0.attn.qkv_proj.weight": torch.eye(64, dtype=torch.float32),
    }


def test_fold_h3_diffusion_model_exact_basis(folder_module, tmp_path):
    source = tmp_path / "model_full.safetensors"
    output = tmp_path / "model_folded.safetensors"

    original = _make_h3_checkpoint()
    save_file(original, str(source))

    report = folder_module.fold_minimax_h3_diffusion_model(
        str(source), str(output), process_device="cpu"
    )
    assert "MiniMax H3 AdaLN Fold complete" in report
    assert "AdaLN layers folded: 4" in report

    converted = load_file(str(output))

    assert "adaln_t_table" in converted
    assert converted["adaln_t_table"].shape == (1025, 8)
    assert converted["adaln_t_table"].dtype == torch.float32

    # Folded AdaLN weight is fp16 while bias and adaln_t_table remain fp32
    assert converted["blocks.0.adaln_proj.linear.weight"].shape == (128, 8)
    assert converted["blocks.0.adaln_proj.linear.weight"].dtype == torch.float16
    assert converted["blocks.0.adaln_proj.linear.bias"].dtype == torch.float32

    # time_embedder should be dropped
    assert "time_embedder.proj_in.weight" not in converted
    assert "time_embedder.proj_out.weight" not in converted

    # Unrelated layers preserved
    assert "blocks.0.attn.qkv_proj.weight" in converted
    assert torch.equal(converted["blocks.0.attn.qkv_proj.weight"], original["blocks.0.attn.qkv_proj.weight"])


def test_fold_h3_discard_patterns(folder_module, tmp_path):
    source = tmp_path / "model_discard.safetensors"
    output = tmp_path / "model_discarded.safetensors"

    original = _make_h3_checkpoint()
    save_file(original, str(source))

    folder_module.fold_minimax_h3_diffusion_model(
        str(source),
        str(output),
        discard_patterns="blocks.0.attn",
        process_device="cpu",
    )
    converted = load_file(str(output))

    assert "blocks.0.attn.qkv_proj.weight" not in converted
    assert "blocks.0.adaln_proj.linear.weight" in converted


def test_fold_h3_keep_mode_whitelists_matching_and_skips_streaming(folder_module, monkeypatch, tmp_path):
    source = tmp_path / "model_keep.safetensors"
    output = tmp_path / "model_kept.safetensors"

    original = _make_h3_checkpoint()
    save_file(original, str(source))

    streamed_keys = []
    orig_async_stream = folder_module.MemoryEfficientSafeOpen.async_stream

    def spy_async_stream(self, keys, *args, **kwargs):
        streamed_keys.extend(keys)
        return orig_async_stream(self, keys, *args, **kwargs)

    monkeypatch.setattr(folder_module.MemoryEfficientSafeOpen, "async_stream", spy_async_stream)

    folder_module.fold_minimax_h3_diffusion_model(
        str(source),
        str(output),
        discard_patterns="blocks.0.attn",
        keep_mode=True,
        process_device="cpu",
    )
    converted = load_file(str(output))

    assert set(converted) == {"blocks.0.attn.qkv_proj.weight"}
    assert "blocks.0.attn.qkv_proj.weight" in streamed_keys
    assert "blocks.0.adaln_proj.linear.weight" not in streamed_keys
    assert "blocks.1.adaln_proj.linear.weight" not in streamed_keys
    assert "time_embedder.proj_in.weight" not in streamed_keys


def test_fold_h3_exclude_patterns_preserves_unfolded_and_retains_time_embedder(folder_module, tmp_path):
    source = tmp_path / "model_partial.safetensors"
    output = tmp_path / "model_partial_folded.safetensors"

    original = _make_h3_checkpoint()
    save_file(original, str(source))

    folder_module.fold_minimax_h3_diffusion_model(
        str(source),
        str(output),
        exclude_patterns="blocks.1",
        include_mode=False,
        process_device="cpu",
    )
    converted = load_file(str(output))

    # Block 0 folded
    assert converted["blocks.0.adaln_proj.linear.weight"].shape == (128, 8)
    # Block 1 kept at full width
    assert converted["blocks.1.adaln_proj.linear.weight"].shape == (128, 2688)

    # time_embedder MUST be retained because block 1 needs it
    assert "time_embedder.proj_in.weight" in converted
    assert "time_embedder.proj_out.weight" in converted


def test_node_schema_and_execution_contract(folder_module, monkeypatch, tmp_path):
    schema = folder_module.MiniMaxH3FoldAdaLN.define_schema()
    assert schema.node_id == "MiniMaxH3FoldAdaLN"
    assert schema.is_output_node is True

    input_ids = [item.id for item in schema.inputs]
    assert "model_name" in input_ids
    assert "output_filename" in input_ids
    assert "exclude_patterns" in input_ids
    assert "include_mode" in input_ids
    assert "keep_mode" in input_ids
    assert input_ids[-1] == "keep_mode"
    assert schema.inputs[-1].default is False
    assert "discard_patterns" in input_ids
    assert "glob_patterns" in input_ids

    # Every input must have a non-empty static tooltip
    for item in schema.inputs:
        assert hasattr(item, "tooltip") and item.tooltip.strip()

    output_displays = [item.display_name for item in schema.outputs]
    assert output_displays == ["output_path", "report"]

    # Test execution
    models_dir = tmp_path / "models"
    diff_dir = models_dir / "diffusion_models"
    diff_dir.mkdir(parents=True)

    source_file = diff_dir / "test_h3_model.safetensors"
    save_file(_make_h3_checkpoint("diffusion_model."), str(source_file))

    monkeypatch.setattr(folder_module.folder_paths, "models_dir", str(models_dir))
    monkeypatch.setattr(
        folder_module.folder_paths,
        "get_full_path_or_raise",
        lambda folder, name: str(diff_dir / name),
    )

    result = folder_module.MiniMaxH3FoldAdaLN.execute(
        model_name="test_h3_model.safetensors",
        output_filename="sub/folded_h3",
        process_device="cpu",
    )

    assert result.args[0] == "sub/folded_h3.safetensors"
    assert "MiniMax H3 AdaLN Fold complete" in result.args[1]
    assert (diff_dir / "sub" / "folded_h3.safetensors").is_file()


def test_unfold_h3_diffusion_model_reconstructs_with_base(folder_module, tmp_path):
    base_file = tmp_path / "model_base.safetensors"
    folded_file = tmp_path / "model_folded.safetensors"
    unfolded_file = tmp_path / "model_unfolded.safetensors"

    original_base = _make_h3_checkpoint()
    save_file(original_base, str(base_file))

    # Fold base model to create folded model A
    folder_module.fold_minimax_h3_diffusion_model(
        str(base_file), str(folded_file), process_device="cpu"
    )

    # Unfold model A using base model B
    report = folder_module.unfold_minimax_h3_diffusion_model(
        str(folded_file), str(base_file), str(unfolded_file), process_device="cpu"
    )
    assert "MiniMax H3 AdaLN Unfold complete" in report
    assert "AdaLN layers unfolded: 2" in report

    reconstructed = load_file(str(unfolded_file))

    # adaln_t_table should be dropped in unfolded output
    assert "adaln_t_table" not in reconstructed

    # time_embedder restored from base model B
    assert "time_embedder.proj_in.weight" in reconstructed
    assert "time_embedder.proj_out.weight" in reconstructed
    assert torch.equal(reconstructed["time_embedder.proj_in.weight"], original_base["time_embedder.proj_in.weight"])
    assert torch.equal(reconstructed["time_embedder.proj_out.weight"], original_base["time_embedder.proj_out.weight"])

    # AdaLN linear weights reconstructed to full width [128, 2688]
    assert reconstructed["blocks.0.adaln_proj.linear.weight"].shape == (128, 2688)
    assert reconstructed["blocks.1.adaln_proj.linear.weight"].shape == (128, 2688)

    # Other tensors preserved
    assert torch.equal(reconstructed["blocks.0.attn.qkv_proj.weight"], original_base["blocks.0.attn.qkv_proj.weight"])


def test_unfold_h3_node_schema_and_execution(folder_module, monkeypatch, tmp_path):
    schema = folder_module.MiniMaxH3UnfoldAdaLN.define_schema()
    assert schema.node_id == "MiniMaxH3UnfoldAdaLN"
    assert schema.is_output_node is True

    input_ids = [item.id for item in schema.inputs]
    assert input_ids == [
        "model_a", "model_b", "output_filename", "discard_patterns",
        "glob_patterns", "curve_rank", "curve_grid", "process_device",
        "exclude_patterns", "include_mode", "keep_mode",
    ]
    assert input_ids[-1] == "keep_mode"
    assert schema.inputs[-1].default is False

    for item in schema.inputs:
        assert hasattr(item, "tooltip") and item.tooltip.strip()

    models_dir = tmp_path / "models"
    diff_dir = models_dir / "diffusion_models"
    diff_dir.mkdir(parents=True)

    base_file = diff_dir / "base.safetensors"
    folded_file = diff_dir / "folded.safetensors"

    save_file(_make_h3_checkpoint(), str(base_file))
    folder_module.fold_minimax_h3_diffusion_model(str(base_file), str(folded_file), process_device="cpu")

    monkeypatch.setattr(folder_module.folder_paths, "models_dir", str(models_dir))
    monkeypatch.setattr(
        folder_module.folder_paths,
        "get_full_path_or_raise",
        lambda folder, name: str(diff_dir / name),
    )

    result = folder_module.MiniMaxH3UnfoldAdaLN.execute(
        model_a="folded.safetensors",
        model_b="base.safetensors",
        output_filename="sub/unfolded_h3",
        process_device="cpu",
    )

    assert result.args[0] == "sub/unfolded_h3.safetensors"
    assert "MiniMax H3 AdaLN Unfold complete" in result.args[1]
    assert (diff_dir / "sub" / "unfolded_h3.safetensors").is_file()


def _make_full_rank_h3_checkpoint(prefix: str = "") -> dict[str, torch.Tensor]:
    torch.manual_seed(17)
    return {
        f"{prefix}time_embedder.proj_in.weight": torch.randn((16, 16), dtype=torch.float32) * 0.25,
        f"{prefix}time_embedder.proj_in.bias": torch.randn(16, dtype=torch.float32) * 0.1,
        f"{prefix}time_embedder.proj_out.weight": torch.randn((2688, 16), dtype=torch.float32) * 0.05,
        f"{prefix}time_embedder.proj_out.bias": torch.randn(2688, dtype=torch.float32) * 0.2,
        f"{prefix}blocks.0.adaln_proj.linear.weight": torch.randn((64, 2688), dtype=torch.float32) * 0.05,
        f"{prefix}blocks.0.adaln_proj.linear.bias": torch.randn(64, dtype=torch.float32) * 0.5,
        f"{prefix}final_layer.adaln_proj.linear.weight": torch.randn((32, 2688), dtype=torch.float32) * 0.05,
        f"{prefix}final_layer.adaln_proj.linear.bias": torch.randn(32, dtype=torch.float32) * 0.5,
    }


def test_fold_centered_pca_matches_full_curve_and_unfolds_cleanly(folder_module, tmp_path):
    source = tmp_path / "full.safetensors"
    folded_centered = tmp_path / "folded_centered.safetensors"
    folded_uncentered = tmp_path / "folded_uncentered.safetensors"
    unfolded_centered = tmp_path / "unfolded_centered.safetensors"

    base = _make_full_rank_h3_checkpoint()
    save_file(base, str(source))

    # Centered PCA (default)
    report_c = folder_module.fold_minimax_h3_diffusion_model(
        str(source), str(folded_centered), process_device="cpu"
    )
    assert "Mode: centered_pca" in report_c
    c_sd = load_file(str(folded_centered))
    assert c_sd["adaln_t_table"].mean(dim=0).abs().max().item() < 1e-5

    curve = folder_module.time_embedding_curve(
        base["time_embedder.proj_in.weight"],
        base["time_embedder.proj_in.bias"],
        base["time_embedder.proj_out.weight"],
        base["time_embedder.proj_out.bias"],
        1025,
        torch.device("cpu"),
    )
    y_true = curve @ base["blocks.0.adaln_proj.linear.weight"].T + base["blocks.0.adaln_proj.linear.bias"]
    y_fold = c_sd["adaln_t_table"] @ c_sd["blocks.0.adaln_proj.linear.weight"].float().T + c_sd["blocks.0.adaln_proj.linear.bias"].float()
    assert (y_fold - y_true).norm() / y_true.norm() < 2e-3

    # Centered fold MUST differ in bias from base bias (includes W @ mean)
    assert not torch.allclose(
        c_sd["blocks.0.adaln_proj.linear.bias"].float(),
        base["blocks.0.adaln_proj.linear.bias"],
        atol=1e-2,
    )

    # Uncentered legacy mode preserves original bias directly
    report_u = folder_module.fold_minimax_h3_diffusion_model(
        str(source), str(folded_uncentered), process_device="cpu", centered=False
    )
    assert "Mode: uncentered_svd" in report_u
    u_sd = load_file(str(folded_uncentered))
    assert u_sd["adaln_t_table"].mean(dim=0).norm().item() > 1e-2
    assert torch.allclose(
        u_sd["blocks.0.adaln_proj.linear.bias"].float(),
        base["blocks.0.adaln_proj.linear.bias"],
        atol=2e-3,
    )

    # Unfolding centered checkpoint restores original biases as well as weights
    folder_module.unfold_minimax_h3_diffusion_model(
        str(folded_centered), str(source), str(unfolded_centered), process_device="cpu"
    )
    unf_sd = load_file(str(unfolded_centered))
    assert torch.allclose(
        unf_sd["blocks.0.adaln_proj.linear.bias"].float(),
        base["blocks.0.adaln_proj.linear.bias"].float(),
        atol=5e-3,
    )
    y_unf = curve @ unf_sd["blocks.0.adaln_proj.linear.weight"].T + unf_sd["blocks.0.adaln_proj.linear.bias"]
    assert (y_unf - y_true).norm() / y_true.norm() < 2e-3


def test_fold_and_unfold_preserve_bias_dtype_when_weight_is_fp16(folder_module, tmp_path):
    source = tmp_path / "base_mixed_dtype.safetensors"
    folded = tmp_path / "folded_mixed_dtype.safetensors"
    unfolded = tmp_path / "unfolded_mixed_dtype.safetensors"

    base = _make_h3_checkpoint()
    base["blocks.0.adaln_proj.linear.weight"] = base["blocks.0.adaln_proj.linear.weight"].to(torch.float16)
    base["blocks.0.adaln_proj.linear.bias"] = base["blocks.0.adaln_proj.linear.bias"].to(torch.float32)
    base["blocks.1.adaln_proj.linear.weight"] = base["blocks.1.adaln_proj.linear.weight"].to(torch.float32)
    base["blocks.1.adaln_proj.linear.bias"] = base["blocks.1.adaln_proj.linear.bias"].to(torch.float16)
    base["blocks.0.attn.qkv_proj.weight"] = base["blocks.0.attn.qkv_proj.weight"].to(torch.bfloat16)
    save_file(base, str(source))

    folder_module.fold_minimax_h3_diffusion_model(
        str(source), str(folded), process_device="cpu", centered=True
    )
    folded_sd = load_file(str(folded))
    assert folded_sd["adaln_t_table"].dtype == torch.float32
    assert folded_sd["blocks.0.adaln_proj.linear.weight"].dtype == torch.float16
    assert folded_sd["blocks.0.adaln_proj.linear.bias"].dtype == torch.float32
    assert folded_sd["blocks.1.adaln_proj.linear.weight"].dtype == torch.float16
    assert folded_sd["blocks.1.adaln_proj.linear.bias"].dtype == torch.float32
    assert folded_sd["blocks.0.attn.qkv_proj.weight"].dtype == torch.bfloat16

    folder_module.unfold_minimax_h3_diffusion_model(
        str(folded), str(source), str(unfolded), process_device="cpu"
    )
    unfolded_sd = load_file(str(unfolded))
    assert unfolded_sd["blocks.0.adaln_proj.linear.weight"].dtype == torch.float16
    assert unfolded_sd["blocks.0.adaln_proj.linear.bias"].dtype == torch.float32
    assert unfolded_sd["blocks.0.attn.qkv_proj.weight"].dtype == torch.bfloat16
