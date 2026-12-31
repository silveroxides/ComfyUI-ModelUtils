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
    diff_schema = format_conversion.DiffusionModelFormatConvert.define_schema()
    assert "source_format" not in {inp.id for inp in diff_schema.inputs}
    listed = artifact_paths.list_dual_folder_models("diffusion_models", "diffusers")
    assert "prefixed_quant.safetensors" in listed
    assert "diffusers/sd3_test.safetensors" in listed

    # 2. Streaming MMDiT conversion (auto-detect + QKV fusion + adaLN shift/scale swap)
    out = format_conversion.DiffusionModelFormatConvert.execute(
        model_name="diffusers/sd3_test.safetensors",
        output_filename="converted_sd3",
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
    with pytest.raises(ValueError, match="quantiz|low-bit"):
        format_conversion.DiffusionModelFormatConvert.execute(
            model_name="diffusers/quant_mmdit.safetensors",
            output_filename="should_fail",
        )

    # 5. wan_animate_2_unwrap: blocks.0.block.attn.weight -> blocks.0.attn.weight
    wan_anim_w = torch.arange(4, dtype=torch.float16).reshape(2, 2)
    wan_anim_src = diffusion_dir / "wan_animate_2.safetensors"
    _write_safetensors(
        str(wan_anim_src),
        {"blocks.0.block.attn.weight": wan_anim_w},
    )
    out_wan = format_conversion.DiffusionModelFormatConvert.execute(
        model_name="wan_animate_2.safetensors",
        output_filename="wan_animate_unwrapped",
    )
    wan_path, wan_report = out_wan.args
    assert "Format: wan_animate_2_unwrap" in wan_report
    wan_tensors, _ = _read_all_tensors(wan_path)
    assert set(wan_tensors.keys()) == {"blocks.0.attn.weight"}
    assert torch.equal(wan_tensors["blocks.0.attn.weight"], wan_anim_w)

    # 6. diffusion_passthrough: native ComfyUI diffusion keys preserved byte-exact
    pass_w = torch.tensor([[1.5, -2.5], [3.0, 4.0]], dtype=torch.bfloat16)
    pass_src = diffusion_dir / "native_flux.safetensors"
    _write_safetensors(
        str(pass_src),
        {"double_blocks.0.img_attn.qkv.weight": pass_w},
    )
    out_pass = format_conversion.DiffusionModelFormatConvert.execute(
        model_name="native_flux.safetensors",
        output_filename="native_flux_out",
    )
    pass_path, pass_report = out_pass.args
    assert "Format: diffusion_passthrough" in pass_report
    pass_tensors, _ = _read_all_tensors(pass_path)
    assert set(pass_tensors.keys()) == {"double_blocks.0.img_attn.qkv.weight"}
    assert torch.equal(pass_tensors["double_blocks.0.img_attn.qkv.weight"], pass_w)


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
            "model.layers.0.self_attn.q_proj.weight": torch.ones((2, 2), dtype=torch.float16),
            "model.layers.0.self_attn.q_proj.comfy_quant": quant_payload,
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

    schema = format_conversion.TransformersToTextEncoderConvert.define_schema()
    input_ids = {inp.id for inp in schema.inputs}
    assert "source_format" not in input_ids

    # 2. hf_llm_text_encoder: preserves vision + lm_head by default & keeps quantized bytes
    out_llm = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="qwen_vl.safetensors",
        output_filename="qwen_te",
    )
    llm_path, llm_report = out_llm.args
    assert Path(llm_path) == text_encoders_dir / "qwen_te.safetensors"
    assert "Format: hf_llm_text_encoder" in llm_report
    llm_tensors, llm_meta = _read_all_tensors(llm_path)
    assert "model.layers.0.self_attn.q_proj.weight" in llm_tensors
    assert torch.equal(
        llm_tensors["model.layers.0.self_attn.q_proj.comfy_quant"], quant_payload
    )
    assert "visual.patch_embed.weight" in llm_tensors
    assert "lm_head.weight" in llm_tensors
    assert llm_meta.get("_quantization_metadata") == '{"format": "fp8"}'

    # Opt-in stripping drops vision + lm_head when explicitly disabled
    out_llm_stripped = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="qwen_vl.safetensors",
        output_filename="qwen_te_text_only",
        keep_vision_weights=False,
        keep_lm_head=False,
    )
    stripped_tensors, _ = _read_all_tensors(out_llm_stripped.args[0])
    assert "visual.patch_embed.weight" not in stripped_tensors
    assert "lm_head.weight" not in stripped_tensors

    # 3. hf_t5_umt5: drops decoder.* and lm_head.*, preserves encoder.* and shared.weight
    out_t5 = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="text_encoders/umt5_full.safetensors",
        output_filename="umt5_te",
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
        )

    # 5. hf_gemma4_text_encoder: official 5-prefix mapping + embedded U8 tokenizer_json
    gemma4_src = transformers_dir / "gemma4_e4b_it.safetensors"
    _write_safetensors(
        str(gemma4_src),
        {
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "model.audio_tower.layers.0.linear.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "model.vision_tower.encoder.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "model.embed_audio.embedding_projection.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "model.embed_vision.embedding_projection.weight": torch.ones((2, 2), dtype=torch.bfloat16),
        },
    )
    gemma4_tok_bytes = b'{"version":"1.0","model":{"type":"BPE"}}'
    (transformers_dir / "gemma4_e4b_it.tokenizer.json").write_bytes(gemma4_tok_bytes)

    out_gemma4 = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="gemma4_e4b_it.safetensors",
        output_filename="gemma4_e4b_te",
    )
    gemma4_path, gemma4_report = out_gemma4.args
    assert "Format: hf_gemma4_text_encoder" in gemma4_report
    assert "tokenizer_json" in gemma4_report
    gemma4_tensors, _ = _read_all_tensors(gemma4_path)
    assert set(gemma4_tensors.keys()) == {
        "model.layers.0.self_attn.q_proj.weight",
        "audio_model.layers.0.linear.weight",
        "vision_model.encoder.weight",
        "audio_projector.embedding_projection.weight",
        "multi_modal_projector.embedding_projection.weight",
        "tokenizer_json",
    }
    assert gemma4_tensors["tokenizer_json"].dtype == torch.uint8
    assert bytes(gemma4_tensors["tokenizer_json"].tolist()) == gemma4_tok_bytes

    # 6. hf_mistral3_text_encoder: language_model.model.* -> model.* + embedded U8 tekken_model
    mistral_src = transformers_dir / "mistral3_small.safetensors"
    _write_safetensors(
        str(mistral_src),
        {
            "language_model.model.layers.0.self_attn.q_proj.weight": torch.ones(
                (2, 2), dtype=torch.bfloat16
            ),
        },
    )
    tekken_bytes = b'{"config":{"pattern":"tekken"}}'
    (transformers_dir / "mistral3_small.tekken.json").write_bytes(tekken_bytes)

    out_mistral = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="mistral3_small.safetensors",
        output_filename="mistral3_te",
    )
    mistral_path, mistral_report = out_mistral.args
    assert "Format: hf_mistral3_text_encoder" in mistral_report
    mistral_tensors, _ = _read_all_tensors(mistral_path)
    assert set(mistral_tensors.keys()) == {
        "model.layers.0.self_attn.q_proj.weight",
        "tekken_model",
    }
    assert mistral_tensors["tekken_model"].dtype == torch.uint8
    assert bytes(mistral_tensors["tekken_model"].tolist()) == tekken_bytes

    # 7. hf_gemma3_vlm_text_encoder: language_model.model.* + vision_tower.* + embedded U8 spiece_model
    gemma3_src = transformers_dir / "gemma3_vlm.safetensors"
    _write_safetensors(
        str(gemma3_src),
        {
            "language_model.model.layers.0.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "vision_tower.encoder.weight": torch.ones((2, 2), dtype=torch.bfloat16),
        },
    )
    spiece_bytes = b"\x08\x01\x12\x04test"
    (transformers_dir / "gemma3_vlm.tokenizer.model").write_bytes(spiece_bytes)

    out_gemma3 = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="gemma3_vlm.safetensors",
        output_filename="gemma3_vlm_te",
    )
    gemma3_path, gemma3_report = out_gemma3.args
    assert "Format: hf_gemma3_vlm_text_encoder" in gemma3_report
    gemma3_tensors, _ = _read_all_tensors(gemma3_path)
    assert set(gemma3_tensors.keys()) == {
        "model.layers.0.weight",
        "encoder.weight",
        "spiece_model",
    }
    assert gemma3_tensors["spiece_model"].dtype == torch.uint8
    assert bytes(gemma3_tensors["spiece_model"].tolist()) == spiece_bytes

    # 8. hf_ovis_2_5_text_encoder: visual_tokenizer.vit.* + llm.model.*
    ovis_src = transformers_dir / "ovis_2_5.safetensors"
    _write_safetensors(
        str(ovis_src),
        {
            "visual_tokenizer.vit.blocks.0.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "llm.model.layers.0.weight": torch.ones((2, 2), dtype=torch.bfloat16),
        },
    )
    out_ovis = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="ovis_2_5.safetensors",
        output_filename="ovis_2_5_te",
    )
    ovis_path, ovis_report = out_ovis.args
    assert "Format: hf_ovis_2_5_text_encoder" in ovis_report
    ovis_tensors, _ = _read_all_tensors(ovis_path)
    assert set(ovis_tensors.keys()) == {
        "blocks.0.weight",
        "model.layers.0.weight",
    }

    # 9. hf_rootless_llm_text_encoder: layers.0.* -> model.layers.0.*
    rootless_src = transformers_dir / "rootless_llm.safetensors"
    _write_safetensors(
        str(rootless_src),
        {
            "layers.0.self_attn.q_proj.weight": torch.ones((2, 2), dtype=torch.bfloat16),
        },
    )
    out_rootless = format_conversion.TransformersToTextEncoderConvert.execute(
        model_name="rootless_llm.safetensors",
        output_filename="rootless_llm_te",
    )
    rootless_path, rootless_report = out_rootless.args
    assert "Format: hf_rootless_llm_text_encoder" in rootless_report
    rootless_tensors, _ = _read_all_tensors(rootless_path)
    assert set(rootless_tensors.keys()) == {"model.layers.0.self_attn.q_proj.weight"}


def test_vae_format_convert_contract(tmp_path, monkeypatch):
    vae_dir = tmp_path / "vae"
    diffusers_dir = tmp_path / "diffusers"
    vae_dir.mkdir()
    diffusers_dir.mkdir()

    def _get_folder_paths(category: str):
        mapping = {
            "vae": [str(vae_dir)],
            "diffusers": [str(diffusers_dir)],
        }
        if category in mapping:
            return mapping[category]
        raise KeyError(category)

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "get_folder_paths", _get_folder_paths)

    # 1. Schema, display name, tooltips, and dual-folder indexing
    _assert_schema_and_tooltips(format_conversion.VAEFormatConvert, "VAEFormatConvert")
    schema = format_conversion.VAEFormatConvert.define_schema()
    assert schema.display_name == "VAE Format Convert"
    assert schema.category == "ModelUtils/Conversion"

    attn_q = torch.arange(16, dtype=torch.float16).reshape(4, 4)
    diffusers_vae_src = diffusers_dir / "sd_vae.safetensors"
    _write_safetensors(
        str(diffusers_vae_src),
        {
            "encoder.down_blocks.0.resnets.0.conv1.weight": torch.ones(
                (4, 4, 3, 3), dtype=torch.float16
            ),
            "encoder.mid_block.attentions.0.to_q.weight": attn_q,
        },
    )

    remap_w = torch.arange(4, dtype=torch.float16).reshape(2, 2)
    remap_src = vae_dir / "remap_vae.safetensors"
    _write_safetensors(
        str(remap_src),
        {"decoder.transformer_blocks.0.weight": remap_w},
    )

    listed = artifact_paths.list_dual_folder_models("vae", "diffusers")
    assert "remap_vae.safetensors" in listed
    assert "diffusers/sd_vae.safetensors" in listed

    # 2. vae_diffusers_2d_to_ldm (including 2D -> 4D attention weight reshape)
    out_2d = format_conversion.VAEFormatConvert.execute(
        model_name="diffusers/sd_vae.safetensors",
        output_filename="converted_sd_vae",
    )
    out_2d_path, out_2d_report = out_2d.args
    assert Path(out_2d_path) == vae_dir / "converted_sd_vae.safetensors"
    assert "Format: vae_diffusers_2d_to_ldm" in out_2d_report
    vae_2d_tensors, _ = _read_all_tensors(out_2d_path)
    assert "encoder.down.0.block.0.conv1.weight" in vae_2d_tensors
    assert "encoder.mid.attn_1.q.weight" in vae_2d_tensors
    assert vae_2d_tensors["encoder.mid.attn_1.q.weight"].shape == (4, 4, 1, 1)
    assert torch.equal(
        vae_2d_tensors["encoder.mid.attn_1.q.weight"],
        attn_q.unsqueeze(-1).unsqueeze(-1),
    )

    # 3. vae_prefix_remap: decoder.transformer_blocks.0.weight -> decoder.blocks.0.weight
    out_remap = format_conversion.VAEFormatConvert.execute(
        model_name="remap_vae.safetensors",
        output_filename="remapped_vae",
    )
    remap_path, remap_report = out_remap.args
    assert "Format: vae_prefix_remap" in remap_report
    remap_tensors, _ = _read_all_tensors(remap_path)
    assert set(remap_tensors.keys()) == {"decoder.blocks.0.weight"}
    assert torch.equal(remap_tensors["decoder.blocks.0.weight"], remap_w)

    # 4. vae_passthrough: native ComfyUI VAE preserved byte-exact
    pass_w = torch.tensor([[[[1.0]], [[2.0]]]], dtype=torch.bfloat16)
    pass_src = vae_dir / "native_vae.safetensors"
    _write_safetensors(
        str(pass_src),
        {"encoder.down.0.block.0.conv1.weight": pass_w},
    )
    out_pass = format_conversion.VAEFormatConvert.execute(
        model_name="native_vae.safetensors",
        output_filename="native_vae_out",
    )
    pass_path, pass_report = out_pass.args
    assert "Format: vae_passthrough" in pass_report
    pass_tensors, _ = _read_all_tensors(pass_path)
    assert set(pass_tensors.keys()) == {"encoder.down.0.block.0.conv1.weight"}
    assert torch.equal(pass_tensors["encoder.down.0.block.0.conv1.weight"], pass_w)

    # 5. Low-bit guard rejects structural VAE reshapes cleanly
    quant_payload = torch.tensor([9, 10, 11, 12], dtype=torch.uint8)
    quant_vae_src = diffusers_dir / "quant_sd_vae.safetensors"
    _write_safetensors(
        str(quant_vae_src),
        {
            "encoder.down_blocks.0.resnets.0.conv1.weight": torch.ones(
                (4, 4, 3, 3), dtype=torch.float16
            ),
            "encoder.mid_block.attentions.0.to_q.weight": attn_q,
            "encoder.mid_block.attentions.0.to_q.comfy_quant": quant_payload,
        },
        metadata={"_quantization_metadata": '{"format": "fp8"}'},
    )
    with pytest.raises(ValueError, match="low-bit|quantiz"):
        format_conversion.VAEFormatConvert.execute(
            model_name="diffusers/quant_sd_vae.safetensors",
            output_filename="quant_vae_should_fail",
        )
