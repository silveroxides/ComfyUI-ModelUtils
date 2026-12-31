import importlib
import os
from pathlib import Path
import sys
import types

import folder_paths
import pytest
import torch
from unifiedefficientloader import MemoryEfficientSafeOpen

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NODES_DIR = _REPO_ROOT / "nodes"
_PKG_NAME = "_modelutils_format_conv_test_pkg"

if _PKG_NAME not in sys.modules:
    pkg = types.ModuleType(_PKG_NAME)
    pkg.__path__ = [str(_NODES_DIR)]
    sys.modules[_PKG_NAME] = pkg

artifact_paths = importlib.import_module(f"{_PKG_NAME}.artifact_paths")
format_conversion = importlib.import_module(f"{_PKG_NAME}.format_conversion")
atomic_uel_writer = importlib.import_module(f"{_PKG_NAME}.uel_io").atomic_uel_writer


def _write_safetensors(
    path: str,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with atomic_uel_writer(path, metadata=metadata) as writer:
        for key, tensor in tensors.items():
            writer.write(key, tensor.cpu().contiguous())


def _read_all_tensors(path: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with MemoryEfficientSafeOpen(path, low_memory=True) as handler:
        keys = list(handler.keys())
        meta = dict(handler.metadata() or {})
        tensors: dict[str, torch.Tensor] = {}
        for batch in handler.async_stream(keys, batch_size=1, pin_memory=False):
            for key, tensor in batch:
                tensors[key] = tensor.clone()
                handler.mark_processed(key)
    return tensors, meta


def _assert_schema_and_tooltips(node_cls, expected_id: str) -> None:
    schema = node_cls.define_schema()
    assert schema.node_id == expected_id
    assert schema.category == "ModelUtils/Conversion"
    assert isinstance(schema.description, str) and schema.description.strip()
    assert schema.inputs
    assert schema.outputs
    for inp in schema.inputs:
        assert isinstance(inp.tooltip, str) and inp.tooltip.strip()
    for out in schema.outputs:
        assert isinstance(out.tooltip, str) and out.tooltip.strip()


def test_diffusion_model_format_convert_contract(tmp_path, monkeypatch):
    diffusion_dir = tmp_path / "diffusion_models"
    diffusers_dir = tmp_path / "diffusers"
    diffusion_dir.mkdir()
    diffusers_dir.mkdir()

    def _get_folder_paths(category: str):
        mapping = {
            "diffusion_models": [str(diffusion_dir)],
            "diffusers": [str(diffusers_dir)],
        }
        if category in mapping:
            return mapping[category]
        raise KeyError(category)

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "get_folder_paths", _get_folder_paths)

    # 1. Dual-folder listing & schema/tooltips
    q = torch.full((2, 4), 1.0, dtype=torch.float16)
    k = torch.full((2, 4), 2.0, dtype=torch.float16)
    v = torch.full((2, 4), 3.0, dtype=torch.float16)
    norm_out = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float16)
    mmdit_src = diffusers_dir / "sd3_test.safetensors"
    _write_safetensors(
        str(mmdit_src),
        {
            "pos_embed.proj.weight": torch.ones((4, 4, 2, 2), dtype=torch.float16),
            "transformer_blocks.0.attn.to_q.weight": q,
            "transformer_blocks.0.attn.to_k.weight": k,
            "transformer_blocks.0.attn.to_v.weight": v,
            "transformer_blocks.0.attn.to_out.0.weight": torch.eye(4, dtype=torch.float16),
            "norm_out.linear.bias": norm_out,
        },
    )

    quant_src = diffusion_dir / "prefixed_quant.safetensors"
    quant_payload = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
    _write_safetensors(
        str(quant_src),
        {
            "model.diffusion_model.conv_in.weight": torch.ones((2, 2), dtype=torch.float16),
            "model.diffusion_model.conv_in.comfy_quant": quant_payload,
        },
        metadata={"_quantization_metadata": '{"format": "fp8"}'},
    )

    _assert_schema_and_tooltips(
        format_conversion.DiffusionModelFormatConvert,
        "DiffusionModelFormatConvert",
    )
    listed = artifact_paths.list_dual_folder_models("diffusion_models", "diffusers")
    assert "prefixed_quant.safetensors" in listed
    assert "diffusers/sd3_test.safetensors" in listed

    # 2. Streaming MMDiT conversion (auto-detect + QKV fusion + adaLN shift/scale swap)
    out = format_conversion.DiffusionModelFormatConvert.execute(
        model_name="diffusers/sd3_test.safetensors",
        output_filename="converted_sd3",
        source_format="auto",
    )
    out_path, report = out.args
    assert Path(out_path) == diffusion_dir / "converted_sd3.safetensors"
    assert "Format: diffusers_mmdit" in report
    tensors, _ = _read_all_tensors(out_path)
    assert "x_embedder.proj.weight" in tensors
    assert "joint_blocks.0.x_block.attn.proj.weight" in tensors
    assert torch.equal(
        tensors["joint_blocks.0.x_block.attn.qkv.weight"],
        torch.cat([q, k, v], dim=0),
    )
    assert torch.equal(
        tensors["final_layer.adaLN_modulation.1.bias"],
        torch.tensor([30.0, 40.0, 10.0, 20.0], dtype=torch.float16),
    )

    # 3. Byte-exact passthrough preserves quantized prefix_normalize checkpoints
    out_q = format_conversion.DiffusionModelFormatConvert.execute(
        model_name="prefixed_quant.safetensors",
        output_filename="stripped_quant",
        source_format="auto",
    )
    q_out_path, q_report = out_q.args
    assert "Format: prefix_normalize" in q_report
    q_tensors, q_meta = _read_all_tensors(q_out_path)
    assert "conv_in.weight" in q_tensors
    assert torch.equal(q_tensors["conv_in.comfy_quant"], quant_payload)
    assert q_meta.get("_quantization_metadata") == '{"format": "fp8"}'

    # 4. Structural transform guard rejects quantized checkpoints cleanly
    quant_mmdit = diffusers_dir / "quant_mmdit.safetensors"
    _write_safetensors(
        str(quant_mmdit),
        {
            "pos_embed.proj.weight": torch.ones((4, 4, 2, 2), dtype=torch.float16),
            "transformer_blocks.0.attn.to_q.weight": q,
            "transformer_blocks.0.attn.to_k.weight": k,
            "transformer_blocks.0.attn.to_v.weight": v,
            "transformer_blocks.0.attn.to_q.comfy_quant": quant_payload,
        },
        metadata={"_quantization_metadata": '{"format": "fp8"}'},
    )
    with pytest.raises(ValueError, match="quantiz"):
        format_conversion.DiffusionModelFormatConvert.execute(
            model_name="diffusers/quant_mmdit.safetensors",
            output_filename="should_fail",
            source_format="diffusers_mmdit",
        )


def test_transformers_to_text_encoder_convert_contract(tmp_path, monkeypatch):
    transformers_dir = tmp_path / "transformers"
    text_encoders_dir = tmp_path / "text_encoders"
    transformers_dir.mkdir()
    text_encoders_dir.mkdir()

    def _get_folder_paths(category: str):
        mapping = {
            "transformers": [str(transformers_dir)],
            "text_encoders": [str(text_encoders_dir)],
        }
        if category in mapping:
            return mapping[category]
        raise KeyError(category)

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "get_folder_paths", _get_folder_paths)

    # 1. Dual-folder listing & schema/tooltips
    quant_payload = torch.tensor([5, 6, 7, 8], dtype=torch.uint8)
    llm_src = transformers_dir / "qwen_vl.safetensors"
    _write_safetensors(
        str(llm_src),
        {
            "language_model.model.layers.0.self_attn.q_proj.weight": torch.ones((2, 2), dtype=torch.float16),
            "language_model.model.layers.0.self_attn.q_proj.comfy_quant": quant_payload,
            "visual.patch_embed.weight": torch.zeros((2, 2), dtype=torch.float16),
            "lm_head.weight": torch.zeros((2, 2), dtype=torch.float16),
        },
        metadata={"_quantization_metadata": '{"format": "fp8"}'},
    )

    t5_src = text_encoders_dir / "umt5_full.safetensors"
    _write_safetensors(
        str(t5_src),
        {
            "shared.weight": torch.ones((4, 4), dtype=torch.float16),
            "encoder.block.0.layer.0.SelfAttention.q.weight": torch.ones((4, 4), dtype=torch.float16),
            "decoder.block.0.layer.0.SelfAttention.q.weight": torch.zeros((4, 4), dtype=torch.float16),
            "lm_head.weight": torch.zeros((4, 4), dtype=torch.float16),
        },
    )

    _assert_schema_and_tooltips(
        format_conversion.TransformersToTextEncoderConvert,
        "TransformersToTextEncoderConvert",
    )
    listed = artifact_paths.list_dual_folder_models("transformers", "text_encoders")
    assert "qwen_vl.safetensors" in listed
    assert "text_encoders/umt5_full.safetensors" in listed

    # 2. hf_llm_text_encoder: drops vision + lm_head by default & preserves quantized bytes
    out_llm = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="qwen_vl.safetensors",
        output_filename="qwen_te",
        source_format="auto",
        keep_vision_weights=False,
        keep_lm_head=False,
    )
    llm_path, llm_report = out_llm.args
    assert Path(llm_path) == text_encoders_dir / "qwen_te.safetensors"
    assert "Format: hf_llm_text_encoder" in llm_report
    llm_tensors, llm_meta = _read_all_tensors(llm_path)
    assert "model.layers.0.self_attn.q_proj.weight" in llm_tensors
    assert torch.equal(
        llm_tensors["model.layers.0.self_attn.q_proj.comfy_quant"], quant_payload
    )
    assert "visual.patch_embed.weight" not in llm_tensors
    assert "lm_head.weight" not in llm_tensors
    assert llm_meta.get("_quantization_metadata") == '{"format": "fp8"}'

    # 3. hf_t5_umt5: drops decoder.* and lm_head.*, preserves encoder.* and shared.weight
    out_t5 = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="text_encoders/umt5_full.safetensors",
        output_filename="umt5_te",
        source_format="auto",
    )
    t5_path, t5_report = out_t5.args
    assert "Format: hf_t5_umt5" in t5_report
    t5_tensors, _ = _read_all_tensors(t5_path)
    assert set(t5_tensors.keys()) == {
        "shared.weight",
        "encoder.block.0.layer.0.SelfAttention.q.weight",
    }

    # 4. hf_openclip_v2: QKV fusion + text_projection transpose + low-bit guard
    q = torch.full((2, 4), 1.0, dtype=torch.float16)
    k = torch.full((2, 4), 2.0, dtype=torch.float16)
    v = torch.full((2, 4), 3.0, dtype=torch.float16)
    proj = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    clip_src = transformers_dir / "openclip_v2.safetensors"
    _write_safetensors(
        str(clip_src),
        {
            "text_model.embeddings.token_embedding.weight": torch.ones((4, 4), dtype=torch.float16),
            "text_model.encoder.layers.0.self_attn.q_proj.weight": q,
            "text_model.encoder.layers.0.self_attn.k_proj.weight": k,
            "text_model.encoder.layers.0.self_attn.v_proj.weight": v,
            "text_projection.weight": proj,
        },
    )
    out_clip = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="openclip_v2.safetensors",
        output_filename="openclip_te",
        source_format="auto",
    )
    clip_path, clip_report = out_clip.args
    assert "Format: hf_openclip_v2" in clip_report
    clip_tensors, _ = _read_all_tensors(clip_path)
    assert torch.equal(
        clip_tensors["transformer.resblocks.0.attn.in_proj_weight"],
        torch.cat([q, k, v], dim=0),
    )
    assert torch.equal(clip_tensors["text_projection"], proj.transpose(0, 1))

    clip_quant_src = transformers_dir / "openclip_quant.safetensors"
    _write_safetensors(
        str(clip_quant_src),
        {
            "text_model.encoder.layers.0.self_attn.q_proj.weight": q,
            "text_model.encoder.layers.0.self_attn.k_proj.weight": k,
            "text_model.encoder.layers.0.self_attn.v_proj.weight": v,
            "text_projection.weight": proj,
            "text_projection.comfy_quant": quant_payload,
        },
        metadata={"_quantization_metadata": '{"format": "fp8"}'},
    )
    with pytest.raises(ValueError, match="quantiz"):
        format_conversion.TransformersToTextEncoderConvert.execute(
            model_name="openclip_quant.safetensors",
            output_filename="openclip_should_fail",
            source_format="hf_openclip_v2",
        )
