import importlib
from pathlib import Path
import sys
import types

import pytest
from safetensors.torch import load_file, save_file
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "modelutils_minimax_convert_tests"


def _load_module(name: str):
    if PACKAGE_NAME not in sys.modules:
        package = types.ModuleType(PACKAGE_NAME)
        package.__path__ = [str(REPO_ROOT)]
        sys.modules[PACKAGE_NAME] = package
    return importlib.import_module(f"{PACKAGE_NAME}.{name}")


@pytest.fixture(scope="module")
def converter():
    return _load_module("nodes.minimax_h3_lora_convert")


def _make_source_tensors(prefix: str = "transformer_blocks.0") -> dict[str, torch.Tensor]:
    tensors = {}
    for offset, part in enumerate(("q", "k", "v"), start=1):
        # Down: rank 2, in_dim 3
        tensors[f"{prefix}.attn.to_{part}.lora_A.default.weight"] = torch.tensor(
            [[1.0, float(offset), 0.0], [0.0, 1.0, float(offset)]],
            dtype=torch.float32,
        )
        # Up: out_dim 2, rank 2
        tensors[f"{prefix}.attn.to_{part}.lora_B.default.weight"] = torch.tensor(
            [[float(offset), 0.0], [0.0, float(offset) + 1.0]],
            dtype=torch.float32,
        )

    # out_proj: rank 2, in_dim 3, out_dim 2
    tensors[f"{prefix}.attn.to_out.0.lora_A.default.weight"] = torch.arange(
        6, dtype=torch.float32
    ).reshape(2, 3)
    tensors[f"{prefix}.attn.to_out.0.lora_B.default.weight"] = torch.arange(
        4, dtype=torch.float32
    ).reshape(2, 2)

    # mlp.fc1 (SwiGLU): rank 2, in_dim 3, out_dim 4 (halves of size 2)
    tensors[f"{prefix}.ff.net.0.proj.lora_A.default.weight"] = torch.ones(
        (2, 3), dtype=torch.float32
    )
    # Val half: rows 0..1 (all 1s), Gate half: rows 2..3 (all 2s)
    tensors[f"{prefix}.ff.net.0.proj.lora_B.default.weight"] = torch.cat(
        [torch.full((2, 2), 1.0), torch.full((2, 2), 2.0)], dim=0
    )

    # mlp.fc2: rank 2, in_dim 4, out_dim 3
    tensors[f"{prefix}.ff.net.2.lora_A.default.weight"] = torch.ones(
        (2, 4), dtype=torch.float32
    )
    tensors[f"{prefix}.ff.net.2.lora_B.default.weight"] = torch.ones(
        (3, 2), dtype=torch.float32
    )

    return tensors


def test_full_rank_qkv_conversion_is_exact(converter, tmp_path):
    source = tmp_path / "source_exact.safetensors"
    output = tmp_path / "output_exact.safetensors"

    original = _make_source_tensors("token_refiner.refiner_blocks.0")
    save_file(original, str(source))

    report = converter.convert_minimax_h3_diffusers_lora(str(source), str(output))
    assert "MiniMax H3 Diffusers LoRA conversion complete" in report
    assert "Fused QKV modules: 1" in report

    converted = load_file(str(output))

    down = converted["diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_A.weight"]
    up = converted["diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_B.weight"]

    # Ranks: 2 + 2 + 2 = 6, in_dim: 3, out_dim: 2 + 2 + 2 = 6
    assert down.shape == (6, 3)
    assert up.shape == (6, 6)

    # Mathematical delta equality: up @ down must equal stacked (up_q @ down_q, up_k @ down_k, up_v @ down_v)
    fused_delta = up @ down
    expected_delta = torch.cat(
        [
            original[f"token_refiner.refiner_blocks.0.attn.to_{p}.lora_B.default.weight"]
            @ original[f"token_refiner.refiner_blocks.0.attn.to_{p}.lora_A.default.weight"]
            for p in ("q", "k", "v")
        ],
        dim=0,
    )
    assert torch.allclose(fused_delta, expected_delta, atol=1e-5, rtol=1e-5)


def test_swiglu_mlp_fc1_halves_swapped(converter, tmp_path):
    source = tmp_path / "source_swiglu.safetensors"
    output = tmp_path / "output_swiglu.safetensors"

    original = _make_source_tensors("transformer_blocks.0")
    save_file(original, str(source))

    converter.convert_minimax_h3_diffusers_lora(str(source), str(output))
    converted = load_file(str(output))

    fc1_b = converted["diffusion_model.blocks.0.mlp.fc1.lora_B.weight"]
    orig_b = original["transformer_blocks.0.ff.net.0.proj.lora_B.default.weight"]

    # In source: top half (rows 0..1) is 1.0, bottom half (rows 2..3) is 2.0
    # In converted: top half must be 2.0 (gate), bottom half must be 1.0 (value)
    assert torch.equal(fc1_b[:2], orig_b[2:])
    assert torch.equal(fc1_b[2:], orig_b[:2])


def test_rejects_incomplete_qkv_group(converter, tmp_path):
    source = _make_source_tensors()
    del source["transformer_blocks.0.attn.to_v.lora_B.default.weight"]

    path = tmp_path / "incomplete.safetensors"
    save_file(source, str(path))

    with pytest.raises(ValueError, match="Incomplete LoRA A/B pair"):
        converter.convert_minimax_h3_diffusers_lora(
            str(path), str(tmp_path / "unused.safetensors")
        )


def test_rejects_unsupported_module(converter, tmp_path):
    source = {"unknown_layer.lora_A.weight": torch.ones(2, 2), "unknown_layer.lora_B.weight": torch.ones(2, 2)}
    path = tmp_path / "unknown.safetensors"
    save_file(source, str(path))

    with pytest.raises(ValueError, match="Unsupported MiniMax H3 Diffusers module"):
        converter.convert_minimax_h3_diffusers_lora(
            str(path), str(tmp_path / "unused.safetensors")
        )


def test_node_schema_and_execution_contract(converter, monkeypatch, tmp_path):
    schema = converter.MiniMaxH3DiffusersLoRAConvert.define_schema()
    assert schema.node_id == "MiniMaxH3DiffusersLoRAConvert"
    assert schema.is_output_node is True

    input_ids = [item.id for item in schema.inputs]
    assert input_ids == ["lora_name", "output_filename"]

    output_displays = [item.display_name for item in schema.outputs]
    assert output_displays == ["output_path", "conversion_report"]

    # Test execution through node
    models_dir = tmp_path / "models"
    loras_dir = models_dir / "loras"
    loras_dir.mkdir(parents=True)

    source_file = loras_dir / "test_diffusers_lora.safetensors"
    save_file(_make_source_tensors(), str(source_file))

    monkeypatch.setattr(converter.folder_paths, "models_dir", str(models_dir))
    monkeypatch.setattr(
        converter.folder_paths,
        "get_full_path_or_raise",
        lambda folder, name: str(loras_dir / name),
    )

    result = converter.MiniMaxH3DiffusersLoRAConvert.execute(
        lora_name="test_diffusers_lora.safetensors",
        output_filename="sub/converted_h3",
    )

    assert result.args[0] == "sub/converted_h3.safetensors"
    assert "MiniMax H3 Diffusers LoRA conversion complete" in result.args[1]
    assert (loras_dir / "sub" / "converted_h3.safetensors").is_file()


def test_lora_down_up_suffixes_supported(converter, tmp_path):
    source = tmp_path / "source_down_up.safetensors"
    output = tmp_path / "output_down_up.safetensors"

    original = _make_source_tensors("transformer_blocks.0")
    # Replace .lora_A/.lora_B with .lora.down/.lora.up on attention layers (DMAD format)
    modified = {}
    for k, v in original.items():
        if ".attn." in k:
            k = k.replace(".lora_A.default.weight", ".lora.down.weight")
            k = k.replace(".lora_B.default.weight", ".lora.up.weight")
        else:
            k = k.replace(".default.weight", ".weight")
        modified[k] = v

    save_file(modified, str(source))
    report = converter.convert_minimax_h3_diffusers_lora(str(source), str(output))
    assert "MiniMax H3 Diffusers LoRA conversion complete" in report
    converted = load_file(str(output))

    assert "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight" in converted
    assert "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight" in converted
    assert "diffusion_model.blocks.0.mlp.fc1.lora_A.weight" in converted
    assert "diffusion_model.blocks.0.mlp.fc1.lora_B.weight" in converted


def test_bare_lora_ab_without_weight_suffix_supported(converter, tmp_path):
    source = tmp_path / "source_bare_ab.safetensors"
    output = tmp_path / "output_bare_ab.safetensors"

    original = _make_source_tensors("token_refiner.refiner_blocks.0")
    modified = {
        k.replace(".default.weight", ""): v
        for k, v in original.items()
    }

    save_file(modified, str(source))
    report = converter.convert_minimax_h3_diffusers_lora(str(source), str(output))
    assert "MiniMax H3 Diffusers LoRA conversion complete" in report
    converted = load_file(str(output))

    assert "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_A.weight" in converted
    assert "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_B.weight" in converted
    assert "diffusion_model.token_refiner.blocks.0.mlp.fc1.lora_A.weight" in converted
    assert "diffusion_model.token_refiner.blocks.0.mlp.fc1.lora_B.weight" in converted


def test_full_replacement_weights_and_biases_convert_to_set_weight(converter, tmp_path):
    import comfy.lora

    source = tmp_path / "source_hybrid_adapter.safetensors"
    output = tmp_path / "output_hybrid_adapter.safetensors"

    tensors = {
        "transformer_blocks.0.attn.to_out.0.lora_A.weight": torch.ones((2, 3), dtype=torch.float32),
        "transformer_blocks.0.attn.to_out.0.lora_B.weight": torch.full((3, 2), 2.0, dtype=torch.float32),
        "transformer_blocks.0.adaln_proj.linear.weight": torch.full((12, 8), 0.5, dtype=torch.float16),
        "audio_proj_out.weight": torch.full((4, 6), 1.5, dtype=torch.float16),
        "audio_proj_out.bias": torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float16),
        "proj_out.weight": torch.full((8, 6), -0.5, dtype=torch.float16),
        "proj_out.bias": torch.zeros((8,), dtype=torch.float16),
        "norm_out.norm.weight": torch.ones((6,), dtype=torch.float16),
        "norm_out.linear.weight": torch.full((12, 8), 0.25, dtype=torch.float16),
        "norm_out.linear.bias": torch.full((12,), 0.75, dtype=torch.float16),
        "time_embedder.table": torch.full((16, 8), 0.125, dtype=torch.float32),
        "token_refiner.final_norm.weight": torch.ones((6,), dtype=torch.bfloat16),
    }
    save_file(tensors, str(source))

    report = converter.convert_minimax_h3_diffusers_lora(str(source), str(output))
    assert "MiniMax H3 Diffusers LoRA conversion complete" in report
    assert "Full replacement tensors (.set_weight): 10" in report
    converted = load_file(str(output))

    expected_keys = {
        "diffusion_model.blocks.0.attn.out_proj.lora_A.weight",
        "diffusion_model.blocks.0.attn.out_proj.lora_B.weight",
        "diffusion_model.blocks.0.adaln_proj.linear.set_weight",
        "diffusion_model.final_layer.audio_out.set_weight",
        "diffusion_model.final_layer.audio_out.bias.set_weight",
        "diffusion_model.final_layer.video_out.set_weight",
        "diffusion_model.final_layer.video_out.bias.set_weight",
        "diffusion_model.final_layer.norm.set_weight",
        "diffusion_model.final_layer.adaln_proj.linear.set_weight",
        "diffusion_model.final_layer.adaln_proj.linear.bias.set_weight",
        "diffusion_model.adaln_t_table.set_weight",
        "diffusion_model.token_refiner.final_norm.set_weight",
    }
    assert set(converted.keys()) == expected_keys
    assert torch.equal(
        converted["diffusion_model.final_layer.audio_out.bias.set_weight"],
        tensors["audio_proj_out.bias"],
    )

    # Verify native ComfyUI model_lora_keys_unet / load_lora consumes every key.
    model_sd_keys = [
        "diffusion_model.blocks.0.attn.out_proj.weight",
        "diffusion_model.blocks.0.adaln_proj.linear.weight",
        "diffusion_model.final_layer.audio_out.weight",
        "diffusion_model.final_layer.audio_out.bias",
        "diffusion_model.final_layer.video_out.weight",
        "diffusion_model.final_layer.video_out.bias",
        "diffusion_model.final_layer.norm.weight",
        "diffusion_model.final_layer.adaln_proj.linear.weight",
        "diffusion_model.final_layer.adaln_proj.linear.bias",
        "diffusion_model.adaln_t_table",
        "diffusion_model.token_refiner.final_norm.weight",
    ]
    key_map = {}
    for k in model_sd_keys:
        if k.endswith(".weight"):
            key_map[k[:-len(".weight")]] = k
        else:
            key_map[k] = k
    patches = comfy.lora.load_lora(converted, key_map, log_missing=False)
    assert set(patches.keys()) == set(model_sd_keys)
    assert patches["diffusion_model.final_layer.audio_out.bias"][0] == "set"


def test_full_replacement_swiglu_qkv_norms_and_folded_bias(converter, tmp_path):
    source = tmp_path / "source_full_specials.safetensors"
    output = tmp_path / "output_full_specials.safetensors"

    fc1_val = torch.full((2, 3), 1.0, dtype=torch.float16)
    fc1_gate = torch.full((2, 3), 2.0, dtype=torch.float16)
    q_w = torch.full((2, 3), 1.0, dtype=torch.float16)
    k_w = torch.full((2, 3), 2.0, dtype=torch.float16)
    v_w = torch.full((2, 3), 3.0, dtype=torch.float16)

    tensors = {
        "transformer_blocks.0.ff.net.0.proj.weight": torch.cat([fc1_val, fc1_gate], dim=0),
        "transformer_blocks.0.attn.to_q.weight": q_w,
        "transformer_blocks.0.attn.to_k.weight": k_w,
        "transformer_blocks.0.attn.to_v.weight": v_w,
        "transformer_blocks.0.adaln_proj.folded_bias": torch.full((6,), 0.5, dtype=torch.float16),
        "transformer_blocks.1.norm1.weight": torch.ones((3,), dtype=torch.float16),
        "transformer_blocks.1.norm2.weight": torch.full((3,), 2.0, dtype=torch.float16),
        "transformer_blocks.1.attn.norm_q.weight": torch.full((3,), 3.0, dtype=torch.float16),
        "transformer_blocks.1.attn.norm_k.weight": torch.full((3,), 4.0, dtype=torch.float16),
        "norm_out.folded_bias": torch.full((6,), -0.25, dtype=torch.float16),
    }
    save_file(tensors, str(source))

    report = converter.convert_minimax_h3_diffusers_lora(str(source), str(output))
    assert "Fused QKV modules: 1" in report
    converted = load_file(str(output))

    fc1_set = converted["diffusion_model.blocks.0.mlp.fc1.set_weight"]
    assert torch.equal(fc1_set[:2], fc1_gate)
    assert torch.equal(fc1_set[2:], fc1_val)

    qkv_set = converted["diffusion_model.blocks.0.attn.qkv_proj.set_weight"]
    assert torch.equal(qkv_set, torch.cat([q_w, k_w, v_w], dim=0))

    assert "diffusion_model.blocks.0.adaln_proj.linear.bias.set_weight" in converted
    assert "diffusion_model.blocks.1.norm1.set_weight" in converted
    assert "diffusion_model.blocks.1.norm2.set_weight" in converted
    assert "diffusion_model.blocks.1.attn.q_norm.set_weight" in converted
    assert "diffusion_model.blocks.1.attn.k_norm.set_weight" in converted
    assert "diffusion_model.final_layer.adaln_proj.linear.bias.set_weight" in converted


def test_lora_weight_and_full_bias_can_coexist_on_same_module(converter, tmp_path):
    source = tmp_path / "coexist.safetensors"
    output = tmp_path / "coexist_out.safetensors"
    save_file(
        {
            "audio_proj_out.lora_A.weight": torch.ones((2, 4), dtype=torch.float32),
            "audio_proj_out.lora_B.weight": torch.ones((3, 2), dtype=torch.float32),
            "audio_proj_out.bias": torch.full((3,), 0.25, dtype=torch.float32),
        },
        str(source),
    )

    converter.convert_minimax_h3_diffusers_lora(str(source), str(output))
    converted = load_file(str(output))
    assert set(converted.keys()) == {
        "diffusion_model.final_layer.audio_out.lora_A.weight",
        "diffusion_model.final_layer.audio_out.lora_B.weight",
        "diffusion_model.final_layer.audio_out.bias.set_weight",
    }


def test_rejects_dwd_and_conflicting_or_incomplete_full_keys(converter, tmp_path):
    dwd_path = tmp_path / "dwd.safetensors"
    save_file({"dwd_norm_out.linear.weight": torch.ones((4, 2))}, str(dwd_path))
    with pytest.raises(ValueError, match="DWD"):
        converter.convert_minimax_h3_diffusers_lora(
            str(dwd_path), str(tmp_path / "unused.safetensors")
        )

    conflict_path = tmp_path / "conflict.safetensors"
    save_file(
        {
            "audio_proj_out.lora_A.weight": torch.ones((2, 4)),
            "audio_proj_out.lora_B.weight": torch.ones((3, 2)),
            "audio_proj_out.weight": torch.ones((3, 4)),
        },
        str(conflict_path),
    )
    with pytest.raises(ValueError, match="Conflicting"):
        converter.convert_minimax_h3_diffusers_lora(
            str(conflict_path), str(tmp_path / "unused.safetensors")
        )

    qkv_path = tmp_path / "incomplete_full_qkv.safetensors"
    save_file({"transformer_blocks.0.attn.to_q.weight": torch.ones((2, 3))}, str(qkv_path))
    with pytest.raises(ValueError, match="Incomplete Q/K/V full weight group"):
        converter.convert_minimax_h3_diffusers_lora(
            str(qkv_path), str(tmp_path / "unused.safetensors")
        )

    dup_bias_path = tmp_path / "dup_bias.safetensors"
    save_file(
        {
            "norm_out.linear.bias": torch.ones((4,)),
            "norm_out.folded_bias": torch.ones((4,)),
        },
        str(dup_bias_path),
    )
    with pytest.raises(ValueError, match="duplicate ComfyUI module keys"):
        converter.convert_minimax_h3_diffusers_lora(
            str(dup_bias_path), str(tmp_path / "unused.safetensors")
        )

    unsupported_path = tmp_path / "unsupported_suffix.safetensors"
    save_file({"audio_proj_out.weird": torch.ones((4,))}, str(unsupported_path))
    with pytest.raises(ValueError, match="unsupported key"):
        converter.convert_minimax_h3_diffusers_lora(
            str(unsupported_path), str(tmp_path / "unused.safetensors")
        )

