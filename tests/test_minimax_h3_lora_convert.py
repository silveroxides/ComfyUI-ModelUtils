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


def test_partial_qkv_lora_zero_pads_missing_projections(converter, tmp_path):
    import comfy.lora

    source_tensors = _make_source_tensors("transformer_blocks.49")
    # Keep only to_k and to_v (drop to_q), matching partial-QKV adapters such as ref2va block 49.
    partial_kv = {
        k: v
        for k, v in source_tensors.items()
        if ".attn.to_k." in k or ".attn.to_v." in k
    }
    src_path = tmp_path / "partial_kv.safetensors"
    out_path = tmp_path / "partial_kv_out.safetensors"
    save_file(partial_kv, str(src_path))

    report = converter.convert_minimax_h3_diffusers_lora(str(src_path), str(out_path))
    assert "Fused QKV modules: 1" in report
    assert "Partial QKV modules zero-padded: 1" in report

    converted = load_file(str(out_path))
    down = converted["diffusion_model.blocks.49.attn.qkv_proj.lora_A.weight"]
    up = converted["diffusion_model.blocks.49.attn.qkv_proj.lora_B.weight"]

    # Present K (rank 2) + V (rank 2) -> compact rank 4, full 3 * 2 = 6 output rows
    assert down.shape == (4, 3)
    assert up.shape == (6, 4)

    expected_delta = torch.cat(
        [
            torch.zeros((2, 3), dtype=torch.float32),
            partial_kv["transformer_blocks.49.attn.to_k.lora_B.default.weight"]
            @ partial_kv["transformer_blocks.49.attn.to_k.lora_A.default.weight"],
            partial_kv["transformer_blocks.49.attn.to_v.lora_B.default.weight"]
            @ partial_kv["transformer_blocks.49.attn.to_v.lora_A.default.weight"],
        ],
        dim=0,
    )
    assert torch.allclose(up @ down, expected_delta, atol=1e-5, rtol=1e-5)

    # Verify ComfyUI LoRA loading applies zero delta to Q and exact deltas to K and V.
    target_key = "diffusion_model.blocks.49.attn.qkv_proj.weight"
    patches = comfy.lora.load_lora(
        converted,
        {"diffusion_model.blocks.49.attn.qkv_proj": target_key},
        log_missing=False,
    )
    assert set(patches.keys()) == {target_key}
    base_weight = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    patched = comfy.lora.calculate_weight(
        [(1.0, patches[target_key], 1.0, None, None)],
        base_weight.clone(),
        target_key,
    )
    assert torch.allclose(patched[:2], base_weight[:2], atol=1e-5, rtol=1e-5)
    assert torch.allclose(patched - base_weight, expected_delta, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("present_parts", [("q", "v"), ("q", "k"), ("q",), ("k",), ("v",)])
def test_partial_qkv_lora_all_subsets_exact(converter, tmp_path, present_parts):
    original = _make_source_tensors("transformer_blocks.7")
    subset = {
        k: v
        for k, v in original.items()
        if any(f".attn.to_{p}." in k for p in present_parts)
    }
    src_path = tmp_path / f"partial_{'_'.join(present_parts)}.safetensors"
    out_path = tmp_path / f"partial_{'_'.join(present_parts)}_out.safetensors"
    save_file(subset, str(src_path))

    converter.convert_minimax_h3_diffusers_lora(str(src_path), str(out_path))
    converted = load_file(str(out_path))
    down = converted["diffusion_model.blocks.7.attn.qkv_proj.lora_A.weight"]
    up = converted["diffusion_model.blocks.7.attn.qkv_proj.lora_B.weight"]

    assert down.shape == (2 * len(present_parts), 3)
    assert up.shape == (6, 2 * len(present_parts))

    expected_chunks = []
    for p in ("q", "k", "v"):
        if p in present_parts:
            expected_chunks.append(
                subset[f"transformer_blocks.7.attn.to_{p}.lora_B.default.weight"]
                @ subset[f"transformer_blocks.7.attn.to_{p}.lora_A.default.weight"]
            )
        else:
            expected_chunks.append(torch.zeros((2, 3), dtype=torch.float32))
    assert torch.allclose(up @ down, torch.cat(expected_chunks, dim=0), atol=1e-5, rtol=1e-5)


def test_partial_qkv_lora_rejects_ambiguous_output_dims(converter, tmp_path):
    tensors = {
        "transformer_blocks.0.attn.to_k.lora_A.weight": torch.ones((2, 3), dtype=torch.float32),
        "transformer_blocks.0.attn.to_k.lora_B.weight": torch.ones((4, 2), dtype=torch.float32),
        "transformer_blocks.0.attn.to_v.lora_A.weight": torch.ones((2, 3), dtype=torch.float32),
        "transformer_blocks.0.attn.to_v.lora_B.weight": torch.ones((6, 2), dtype=torch.float32),
    }
    src_path = tmp_path / "ambiguous_qkv.safetensors"
    save_file(tensors, str(src_path))

    with pytest.raises(ValueError, match="Cannot infer missing Q/K/V LoRA output dimension"):
        converter.convert_minimax_h3_diffusers_lora(
            str(src_path), str(tmp_path / "unused.safetensors")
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
    assert input_ids == ["lora_name", "output_filename", "reference_base_model"]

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


def _make_reference_unpruned_base(
    t_in: int = 8, t_hidden: int = 16, t_dim: int = 32, seed: int = 7
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "diffusion_model.time_embedder.proj_in.weight": torch.randn((t_hidden, t_in), generator=gen, dtype=torch.float32) * 0.1,
        "diffusion_model.time_embedder.proj_in.bias": torch.randn((t_hidden,), generator=gen, dtype=torch.float32) * 0.05,
        "diffusion_model.time_embedder.proj_out.weight": torch.randn((t_dim, t_hidden), generator=gen, dtype=torch.float32) * 0.1,
        "diffusion_model.time_embedder.proj_out.bias": torch.randn((t_dim,), generator=gen, dtype=torch.float32) * 0.05,
        "diffusion_model.blocks.0.adaln_proj.linear.weight": torch.randn((12, t_dim), generator=gen, dtype=torch.bfloat16),
        "diffusion_model.blocks.0.adaln_proj.linear.bias": torch.randn((12,), generator=gen, dtype=torch.bfloat16),
        "diffusion_model.final_layer.adaln_proj.linear.weight": torch.randn((6, t_dim), generator=gen, dtype=torch.bfloat16),
        "diffusion_model.final_layer.adaln_proj.linear.bias": torch.randn((6,), generator=gen, dtype=torch.bfloat16),
    }


def test_unfold_adaln_to_lora_factors_matches_folded_curve_forward(converter, monkeypatch, tmp_path):
    import comfy.lora
    fold_mod = _load_module("nodes.minimax_h3_fold")

    ref_tensors = _make_reference_unpruned_base(t_in=8, t_hidden=16, t_dim=32)
    ref_path = tmp_path / "ref_base.safetensors"
    save_file(ref_tensors, str(ref_path))

    curve_x = fold_mod.time_embedding_curve(
        ref_tensors["diffusion_model.time_embedder.proj_in.weight"],
        ref_tensors["diffusion_model.time_embedder.proj_in.bias"],
        ref_tensors["diffusion_model.time_embedder.proj_out.weight"],
        ref_tensors["diffusion_model.time_embedder.proj_out.bias"],
        1025,
        torch.device("cpu"),
    )
    mean = curve_x.mean(dim=0)
    u_c, s_c, vh_c = torch.linalg.svd(curve_x - mean, full_matrices=False)
    # Apply arbitrary +/-1 sign flips to simulate a different SVD backend creating the pruned checkpoint
    sign_flips = torch.tensor([1.0, -1.0, 1.0, -1.0])
    basis_true = vh_c[:4] * sign_flips[:, None]  # [4, 32]
    c_table = (u_c[:, :4] * s_c[:4]) * sign_flips[None, :]  # [1025, 4]

    gen = torch.Generator().manual_seed(99)
    base_block_w = ref_tensors["diffusion_model.blocks.0.adaln_proj.linear.weight"].float()
    base_block_b = ref_tensors["diffusion_model.blocks.0.adaln_proj.linear.bias"].float()
    base_final_w = ref_tensors["diffusion_model.final_layer.adaln_proj.linear.weight"].float()
    base_final_b = ref_tensors["diffusion_model.final_layer.adaln_proj.linear.bias"].float()

    # Simulate fine-tuned pruned weights correlated with base_w @ basis_true.T, plus folded bias on final_layer
    w_block_folded = (base_block_w @ basis_true.T + 0.05 * torch.randn((12, 4), generator=gen)).half()
    w_final_folded = (base_final_w @ basis_true.T + 0.05 * torch.randn((6, 4), generator=gen)).half()
    b_final_folded = (base_final_b + base_final_w @ mean + 0.1 * torch.randn((6,), generator=gen)).half()

    adapter_tensors = {
        "transformer_blocks.0.attn.to_out.0.lora_A.weight": torch.ones((2, 4), dtype=torch.float32),
        "transformer_blocks.0.attn.to_out.0.lora_B.weight": torch.ones((4, 2), dtype=torch.float32),
        "transformer_blocks.0.adaln_proj.linear.weight": w_block_folded,
        "norm_out.linear.weight": w_final_folded,
        "norm_out.linear.bias": b_final_folded,
        "audio_proj_out.bias": torch.tensor([0.1, 0.2], dtype=torch.float16),
    }
    adapter_path = tmp_path / "folded_adapter.safetensors"
    output_path = tmp_path / "unfolded_lora.safetensors"
    save_file(adapter_tensors, str(adapter_path))

    report = converter.convert_minimax_h3_diffusers_lora(
        str(adapter_path), str(output_path), reference_model_path=str(ref_path)
    )
    assert "Unfolded AdaLN LoRA modules: 2" in report
    assert "Full replacement tensors (.set_weight): 2" in report

    converted = load_file(str(output_path))
    assert "diffusion_model.blocks.0.adaln_proj.linear.set_weight" not in converted
    assert "diffusion_model.final_layer.adaln_proj.linear.set_weight" not in converted
    assert "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight" in converted
    assert "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight" in converted
    assert "diffusion_model.blocks.0.adaln_proj.linear.diff_b" in converted
    assert "diffusion_model.final_layer.adaln_proj.linear.lora_A.weight" in converted
    assert "diffusion_model.final_layer.adaln_proj.linear.lora_B.weight" in converted
    assert "diffusion_model.final_layer.adaln_proj.linear.bias.set_weight" in converted
    assert "diffusion_model.final_layer.adaln_proj.linear.diff_b" not in converted
    assert "diffusion_model.final_layer.audio_out.bias.set_weight" in converted

    lora_a = converted["diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight"]
    lora_b = converted["diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight"]
    diff_b = converted["diffusion_model.blocks.0.adaln_proj.linear.diff_b"]
    assert lora_a.shape == (4, 32)
    assert lora_b.shape == (12, 4)
    assert diff_b.shape == (12,)

    # 1. Verify blocks.0 unfolded curve output matches pruned curve output (+ base orthogonal residual)
    w_block_unfolded = base_block_w + (lora_b.float() @ lora_a.float())
    b_block_unfolded = base_block_b + diff_b.float()
    out_block_unfolded = curve_x @ w_block_unfolded.T + b_block_unfolded
    b_block_pruned = base_block_b + base_block_w @ mean
    out_block_folded_plus_orth = (
        c_table @ w_block_folded.float().T
        + b_block_pruned
        + (curve_x - mean - c_table @ basis_true) @ base_block_w.T
    )
    assert torch.allclose(out_block_unfolded, out_block_folded_plus_orth, atol=2e-2, rtol=2e-2)

    # 2. Verify final_layer unfolded curve output (with unfolded .bias.set_weight) matches folded output
    fin_a = converted["diffusion_model.final_layer.adaln_proj.linear.lora_A.weight"].float()
    fin_b = converted["diffusion_model.final_layer.adaln_proj.linear.lora_B.weight"].float()
    fin_bias = converted["diffusion_model.final_layer.adaln_proj.linear.bias.set_weight"].float()
    w_final_unfolded = base_final_w + (fin_b @ fin_a)
    out_final_unfolded = curve_x @ w_final_unfolded.T + fin_bias
    out_final_folded_plus_orth = (
        c_table @ w_final_folded.float().T
        + b_final_folded.float()
        + (curve_x - mean - c_table @ basis_true) @ base_final_w.T
    )
    assert torch.allclose(out_final_unfolded, out_final_folded_plus_orth, atol=2e-2, rtol=2e-2)

    # Orthogonal complement of delta vanishes: delta only alters the centered curve subspace
    delta = lora_b.float() @ lora_a.float()
    orth_proj = delta - (delta @ basis_true.T) @ basis_true
    assert torch.allclose(orth_proj, torch.zeros_like(orth_proj), atol=1e-2)

    # Verify ComfyUI load_lora consumes every key (including .diff_b and .bias.set_weight)
    key_map = {
        "diffusion_model.blocks.0.attn.out_proj": "diffusion_model.blocks.0.attn.out_proj.weight",
        "diffusion_model.blocks.0.adaln_proj.linear": "diffusion_model.blocks.0.adaln_proj.linear.weight",
        "diffusion_model.final_layer.adaln_proj.linear": "diffusion_model.final_layer.adaln_proj.linear.weight",
        "diffusion_model.final_layer.adaln_proj.linear.bias": "diffusion_model.final_layer.adaln_proj.linear.bias",
        "diffusion_model.final_layer.audio_out.bias": "diffusion_model.final_layer.audio_out.bias",
    }
    patches = comfy.lora.load_lora(converted, key_map, log_missing=False)
    expected_patched = set(key_map.values()) | {"diffusion_model.blocks.0.adaln_proj.linear.bias"}
    assert set(patches.keys()) == expected_patched

    # Test node execute path with reference_base_model
    models_dir = tmp_path / "models"
    loras_dir = models_dir / "loras"
    dm_dir = models_dir / "diffusion_models"
    loras_dir.mkdir(parents=True)
    dm_dir.mkdir(parents=True)
    save_file(adapter_tensors, str(loras_dir / "adapter.safetensors"))
    save_file(ref_tensors, str(dm_dir / "ref.safetensors"))
    monkeypatch.setattr(converter.folder_paths, "models_dir", str(models_dir))
    monkeypatch.setattr(
        converter.folder_paths,
        "get_full_path_or_raise",
        lambda folder, name: str((loras_dir if folder == "loras" else dm_dir) / name),
    )
    res = converter.MiniMaxH3DiffusersLoRAConvert.execute(
        lora_name="adapter.safetensors",
        output_filename="unfolded_exec",
        reference_base_model="ref.safetensors",
    )
    assert res.args[0] == "unfolded_exec.safetensors"
    assert "Unfolded AdaLN LoRA modules: 2" in res.args[1]


def test_unfold_adaln_validation_and_already_unfolded_passthrough(converter, tmp_path):
    ref_tensors = _make_reference_unpruned_base(t_in=8, t_hidden=16, t_dim=32)

    # Already unfolded AdaLN weight stays .set_weight
    already_unfolded = tmp_path / "already_unfolded.safetensors"
    save_file({"transformer_blocks.0.adaln_proj.linear.weight": torch.ones((12, 32), dtype=torch.float16)}, str(already_unfolded))
    ref_path = tmp_path / "ref_ok.safetensors"
    save_file(ref_tensors, str(ref_path))
    out_ok = tmp_path / "out_ok.safetensors"
    report = converter.convert_minimax_h3_diffusers_lora(
        str(already_unfolded), str(out_ok), reference_model_path=str(ref_path)
    )
    assert "Unfolded AdaLN LoRA modules: 0" in report
    assert "diffusion_model.blocks.0.adaln_proj.linear.set_weight" in load_file(str(out_ok))

    # Folded adapter for validation checks
    folded_adapter = tmp_path / "folded.safetensors"
    save_file({"transformer_blocks.0.adaln_proj.linear.weight": torch.ones((12, 4), dtype=torch.float16)}, str(folded_adapter))

    # Missing time_embedder
    no_te = tmp_path / "no_te.safetensors"
    save_file({"diffusion_model.blocks.0.adaln_proj.linear.weight": torch.ones((12, 32))}, str(no_te))
    with pytest.raises(ValueError, match="time_embedder"):
        converter.convert_minimax_h3_diffusers_lora(
            str(folded_adapter), str(tmp_path / "u1.safetensors"), reference_model_path=str(no_te)
        )

    # Quantized reference AdaLN
    quant_ref = dict(ref_tensors)
    quant_ref["diffusion_model.blocks.0.adaln_proj.linear.weight"] = torch.ones((12, 32), dtype=torch.int8)
    quant_ref["diffusion_model.blocks.0.adaln_proj.linear.comfy_quant"] = torch.tensor([1], dtype=torch.uint8)
    quant_path = tmp_path / "quant_ref.safetensors"
    save_file(quant_ref, str(quant_path))
    with pytest.raises(ValueError, match="quantized"):
        converter.convert_minimax_h3_diffusers_lora(
            str(folded_adapter), str(tmp_path / "u2.safetensors"), reference_model_path=str(quant_path)
        )

    # Missing matching block AdaLN key in reference
    missing_block_ref = dict(ref_tensors)
    del missing_block_ref["diffusion_model.blocks.0.adaln_proj.linear.weight"]
    missing_block_path = tmp_path / "missing_block_ref.safetensors"
    save_file(missing_block_ref, str(missing_block_path))
    with pytest.raises(ValueError, match="missing AdaLN weight"):
        converter.convert_minimax_h3_diffusers_lora(
            str(folded_adapter), str(tmp_path / "u3.safetensors"), reference_model_path=str(missing_block_path)
        )


def test_align_folded_adapter_to_uncentered_and_centered_folded_references(converter, tmp_path):
    import comfy.lora

    fold_mod = _load_module("nodes.minimax_h3_fold")
    ref_raw = _make_reference_unpruned_base(t_in=8, t_hidden=16, t_dim=32)
    curve_x = fold_mod.time_embedding_curve(
        ref_raw["diffusion_model.time_embedder.proj_in.weight"],
        ref_raw["diffusion_model.time_embedder.proj_in.bias"],
        ref_raw["diffusion_model.time_embedder.proj_out.weight"],
        ref_raw["diffusion_model.time_embedder.proj_out.bias"],
        1025,
        torch.device("cpu"),
    )
    curve_mean = curve_x.mean(dim=0)

    # Source centered-PCA Diffusers adapter (rank 4)
    u_src, s_src, vh_src = torch.linalg.svd(curve_x - curve_mean, full_matrices=False)
    basis_src = vh_src[:4]
    table_src = u_src[:, :4] * s_src[:4]

    gen = torch.Generator().manual_seed(123)
    base_bw = ref_raw["diffusion_model.blocks.0.adaln_proj.linear.weight"].float()
    base_bb = ref_raw["diffusion_model.blocks.0.adaln_proj.linear.bias"].float()
    base_fw = ref_raw["diffusion_model.final_layer.adaln_proj.linear.weight"].float()
    base_fb = ref_raw["diffusion_model.final_layer.adaln_proj.linear.bias"].float()

    w_block_src = (base_bw @ basis_src.T + 0.05 * torch.randn((12, 4), generator=gen)).half()
    w_final_src = (base_fw @ basis_src.T + 0.05 * torch.randn((6, 4), generator=gen)).half()
    b_final_src = (base_fb + base_fw @ curve_mean + 0.1 * torch.randn((6,), generator=gen)).half()

    adapter_path = tmp_path / "centered_adapter.safetensors"
    save_file(
        {
            "transformer_blocks.0.adaln_proj.linear.weight": w_block_src,
            "norm_out.linear.weight": w_final_src,
            "norm_out.linear.bias": b_final_src,
        },
        str(adapter_path),
    )

    # (a) Uncentered SVD folded reference (nonzero mean in adaln_t_table, unshifted bias)
    u_unc, s_unc, vh_unc = torch.linalg.svd(curve_x, full_matrices=False)
    basis_unc = vh_unc[:4]
    table_unc = u_unc[:, :4] * s_unc[:4]
    unc_ref_path = tmp_path / "unc_folded_ref.safetensors"
    save_file(
        {
            "diffusion_model.adaln_t_table": table_unc.half().contiguous(),
            "diffusion_model.blocks.0.adaln_proj.linear.weight": (base_bw @ basis_unc.T).half(),
            "diffusion_model.blocks.0.adaln_proj.linear.bias": base_bb.half(),
            "diffusion_model.final_layer.adaln_proj.linear.weight": (base_fw @ basis_unc.T).half(),
            "diffusion_model.final_layer.adaln_proj.linear.bias": base_fb.half(),
        },
        str(unc_ref_path),
    )
    out_unc = tmp_path / "out_unc.safetensors"
    report_unc = converter.convert_minimax_h3_diffusers_lora(
        str(adapter_path), str(out_unc), reference_model_path=str(unc_ref_path)
    )
    assert "Aligned folded AdaLN modules: 2" in report_unc
    assert "Unfolded AdaLN LoRA modules: 0" in report_unc
    assert "Full replacement tensors (.set_weight): 3" in report_unc

    conv_unc = load_file(str(out_unc))
    assert "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight" not in conv_unc
    assert "diffusion_model.blocks.0.adaln_proj.linear.set_weight" in conv_unc
    assert "diffusion_model.blocks.0.adaln_proj.linear.diff_b" in conv_unc
    assert "diffusion_model.final_layer.adaln_proj.linear.set_weight" in conv_unc
    assert "diffusion_model.final_layer.adaln_proj.linear.bias.set_weight" in conv_unc

    y_block_got = (
        table_unc @ conv_unc["diffusion_model.blocks.0.adaln_proj.linear.set_weight"].float().T
        + base_bb
        + conv_unc["diffusion_model.blocks.0.adaln_proj.linear.diff_b"].float()
    )
    y_block_want = table_src @ w_block_src.float().T + (base_bb + base_bw @ curve_mean)
    assert torch.allclose(y_block_got, y_block_want, atol=2e-2, rtol=2e-2)

    y_final_got = (
        table_unc @ conv_unc["diffusion_model.final_layer.adaln_proj.linear.set_weight"].float().T
        + conv_unc["diffusion_model.final_layer.adaln_proj.linear.bias.set_weight"].float()
    )
    y_final_want = table_src @ w_final_src.float().T + b_final_src.float()
    assert torch.allclose(y_final_got, y_final_want, atol=2e-2, rtol=2e-2)

    key_map = {
        "diffusion_model.blocks.0.adaln_proj.linear": "diffusion_model.blocks.0.adaln_proj.linear.weight",
        "diffusion_model.final_layer.adaln_proj.linear": "diffusion_model.final_layer.adaln_proj.linear.weight",
        "diffusion_model.final_layer.adaln_proj.linear.bias": "diffusion_model.final_layer.adaln_proj.linear.bias",
    }
    patches = comfy.lora.load_lora(conv_unc, key_map, log_missing=False)
    assert set(patches.keys()) == {
        "diffusion_model.blocks.0.adaln_proj.linear.weight",
        "diffusion_model.blocks.0.adaln_proj.linear.bias",
        "diffusion_model.final_layer.adaln_proj.linear.weight",
        "diffusion_model.final_layer.adaln_proj.linear.bias",
    }

    # (b) Centered-PCA folded reference with flipped column signs
    sign_flips = torch.tensor([-1.0, 1.0, -1.0, 1.0])
    basis_flipped = basis_src * sign_flips[:, None]
    table_flipped = table_src * sign_flips[None, :]
    centered_ref_path = tmp_path / "centered_flipped_ref.safetensors"
    save_file(
        {
            "diffusion_model.adaln_t_table": table_flipped.half().contiguous(),
            "diffusion_model.blocks.0.adaln_proj.linear.weight": (base_bw @ basis_flipped.T).half(),
            "diffusion_model.blocks.0.adaln_proj.linear.bias": (base_bb + base_bw @ curve_mean).half(),
            "diffusion_model.final_layer.adaln_proj.linear.weight": (base_fw @ basis_flipped.T).half(),
            "diffusion_model.final_layer.adaln_proj.linear.bias": (base_fb + base_fw @ curve_mean).half(),
        },
        str(centered_ref_path),
    )
    out_centered = tmp_path / "out_centered.safetensors"
    converter.convert_minimax_h3_diffusers_lora(
        str(adapter_path), str(out_centered), reference_model_path=str(centered_ref_path)
    )
    conv_centered = load_file(str(out_centered))
    assert "diffusion_model.blocks.0.adaln_proj.linear.diff_b" not in conv_centered
    y_cent_got = (
        table_flipped @ conv_centered["diffusion_model.blocks.0.adaln_proj.linear.set_weight"].float().T
        + (base_bb + base_bw @ curve_mean)
    )
    assert torch.allclose(y_cent_got, y_block_want, atol=2e-2, rtol=2e-2)


def test_folded_reference_validation(converter, tmp_path):
    folded_ref_path = tmp_path / "folded_ref.safetensors"
    save_file(
        {
            "diffusion_model.adaln_t_table": torch.randn((32, 4), dtype=torch.float16),
            "diffusion_model.blocks.0.adaln_proj.linear.weight": torch.randn((12, 4), dtype=torch.float16),
        },
        str(folded_ref_path),
    )

    bad_rank_adapter = tmp_path / "bad_rank.safetensors"
    save_file(
        {"transformer_blocks.0.adaln_proj.linear.weight": torch.ones((12, 8), dtype=torch.float16)},
        str(bad_rank_adapter),
    )
    with pytest.raises(ValueError, match="does not match folded reference rank"):
        converter.convert_minimax_h3_diffusers_lora(
            str(bad_rank_adapter), str(tmp_path / "f1.safetensors"), reference_model_path=str(folded_ref_path)
        )

    quant_folded_path = tmp_path / "quant_folded_ref.safetensors"
    save_file(
        {
            "diffusion_model.adaln_t_table": torch.randn((32, 4), dtype=torch.float16),
            "diffusion_model.blocks.0.adaln_proj.linear.weight": torch.ones((12, 4), dtype=torch.int8),
            "diffusion_model.blocks.0.adaln_proj.linear.comfy_quant": torch.tensor([1], dtype=torch.uint8),
        },
        str(quant_folded_path),
    )
    ok_adapter = tmp_path / "ok_rank4.safetensors"
    save_file(
        {"transformer_blocks.0.adaln_proj.linear.weight": torch.ones((12, 4), dtype=torch.float16)},
        str(ok_adapter),
    )
    with pytest.raises(ValueError, match="quantized"):
        converter.convert_minimax_h3_diffusers_lora(
            str(ok_adapter), str(tmp_path / "f2.safetensors"), reference_model_path=str(quant_folded_path)
        )

    # Mixed-precision reference: unrelated attention layer quantized + _quantization_metadata,
    # while adaln_t_table and adaln_proj.linear remain unquantized -> succeeds cleanly
    mixed_quant_path = tmp_path / "mixed_quant_folded_ref.safetensors"
    save_file(
        {
            "diffusion_model.adaln_t_table": torch.randn((32, 4), dtype=torch.float16),
            "diffusion_model.blocks.0.adaln_proj.linear.weight": torch.randn((12, 4), dtype=torch.float16),
            "diffusion_model.blocks.0.attn.qkv_proj.weight": torch.ones((16, 16), dtype=torch.int8),
            "diffusion_model.blocks.0.attn.qkv_proj.comfy_quant": torch.tensor([1], dtype=torch.uint8),
        },
        str(mixed_quant_path),
        metadata={"_quantization_metadata": '{"format_version":"1.0","layers":{"blocks.0.attn.qkv_proj":{"format":"int8_blockwise"}}}'},
    )
    out_mixed = tmp_path / "out_mixed.safetensors"
    mixed_report = converter.convert_minimax_h3_diffusers_lora(
        str(ok_adapter), str(out_mixed), reference_model_path=str(mixed_quant_path)
    )
    assert "Aligned folded AdaLN modules: 1" in mixed_report

