import importlib
import os
import sys
import types
from pathlib import Path

import folder_paths
import gguf
import numpy as np
import pytest
import torch
from unifiedefficientloader import MemoryEfficientSafeOpen

_NODES_DIR = Path(__file__).resolve().parents[1] / "nodes"
_PKG_NAME = "_modelutils_nodes_pkg"
if _PKG_NAME not in sys.modules:
    _pkg = types.ModuleType(_PKG_NAME)
    _pkg.__path__ = [str(_NODES_DIR)]
    sys.modules[_PKG_NAME] = _pkg

GGUFToSafetensorsConvert = importlib.import_module(
    f"{_PKG_NAME}.gguf_convert"
).GGUFToSafetensorsConvert


def _read_safetensors_uel(path: str) -> dict[str, torch.Tensor]:
    loaded: dict[str, torch.Tensor] = {}
    with MemoryEfficientSafeOpen(path, low_memory=True) as handler:
        keys = list(handler.keys())
        for batch in handler.async_stream(keys, batch_size=2, pin_memory=False):
            for key, tensor in batch:
                loaded[key] = tensor.clone()
                handler.mark_processed(key)
    return loaded


def _write_gguf(
    path: Path,
    arch: str,
    tensors: list[
        tuple[str, np.ndarray, gguf.GGMLQuantizationType | None, tuple[int, ...] | None]
    ],
    kv_int: dict[str, int] | None = None,
    kv_str: dict[str, str] | None = None,
    kv_arrays: dict[str, list] | None = None,
) -> None:
    writer = gguf.GGUFWriter(str(path), arch)
    for k, v in (kv_int or {}).items():
        writer.add_uint32(k, v)
    for k, v in (kv_str or {}).items():
        writer.add_string(k, v)
    for k, v in (kv_arrays or {}).items():
        writer.add_array(k, v)
    for name, arr, raw_dtype, raw_shape in tensors:
        if raw_dtype is not None:
            writer.add_tensor(name, arr, raw_shape=raw_shape, raw_dtype=raw_dtype)
        else:
            writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _torch_bf16_to_raw_u8(tensor: torch.Tensor) -> np.ndarray:
    bf16 = tensor.to(torch.bfloat16).contiguous()
    return bf16.view(torch.uint8).numpy().reshape(bf16.shape[:-1] + (bf16.shape[-1] * 2,))


def test_gguf_to_safetensors_convert_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_dir = tmp_path / "models"
    unet_gguf_dir = models_dir / "unet_gguf"
    transformers_dir = models_dir / "transformers"
    unet_gguf_dir.mkdir(parents=True)
    transformers_dir.mkdir(parents=True)

    def _get_folder_paths(category: str):
        return [str(models_dir / category)]

    monkeypatch.setattr(folder_paths, "models_dir", str(models_dir))
    monkeypatch.setattr(folder_paths, "get_folder_paths", _get_folder_paths)

    # 1. Schema and tooltips contract
    schema = GGUFToSafetensorsConvert.define_schema()
    assert schema.node_id == "GGUFToSafetensorsConvert"
    assert schema.display_name == "GGUF to Safetensors Convert"
    assert schema.category == "ModelUtils/Conversion"
    assert schema.description and len(schema.description.strip()) > 20
    for inp in schema.inputs:
        assert inp.tooltip and len(inp.tooltip.strip()) > 10
    for out in schema.outputs:
        assert out.tooltip and len(out.tooltip.strip()) > 10

    # 2. Strict lazy gguf import guard
    dummy_gguf = unet_gguf_dir / "dummy.gguf"
    _write_gguf(
        dummy_gguf,
        "llama",
        [("output.weight", np.ones((2, 2), dtype=np.float16), None, None)],
    )
    monkeypatch.setitem(sys.modules, "gguf", None)
    with pytest.raises(RuntimeError, match="pip install gguf"):
        GGUFToSafetensorsConvert.execute(
            gguf_model="unet_gguf/dummy.gguf",
            output_category="transformers",
            output_filename="should_fail",
        )
    monkeypatch.setitem(sys.modules, "gguf", gguf)

    # 3. Lossless BF16 + F16 conversion, lm_head preservation, and RoPE un-permutation on llama
    q_orig = torch.arange(32, dtype=torch.float16).reshape(8, 4)
    # Simulate llama.cpp interleaved RoPE layout for n_heads=2, head_dim=4
    q_interleaved = q_orig.reshape(2, 2, 2, 4).transpose(1, 2).contiguous().reshape(8, 4)
    lm_head_bf16 = torch.linspace(-1.0, 1.0, 12, dtype=torch.bfloat16).reshape(3, 4)
    llama_path = unet_gguf_dir / "llama_test.gguf"
    _write_gguf(
        llama_path,
        "llama",
        [
            ("blk.0.attn_q.weight", q_interleaved.numpy(), None, None),
            ("blk.0.attn_k.weight", q_interleaved.numpy(), None, None),
            (
                "output.weight",
                _torch_bf16_to_raw_u8(lm_head_bf16),
                gguf.GGMLQuantizationType.BF16,
                None,
            ),
        ],
        kv_int={"llama.attention.head_count": 2, "llama.attention.head_count_kv": 2},
        kv_str={"tokenizer.ggml.model": "gpt2"},
        kv_arrays={
            "tokenizer.ggml.tokens": ["<unk>", "hello", "world", "he", "llo"],
            "tokenizer.ggml.merges": ["he llo"],
            "tokenizer.ggml.token_type": [3, 1, 1, 1, 1],
        },
    )
    llama_out = GGUFToSafetensorsConvert.execute(
        gguf_model="unet_gguf/llama_test.gguf",
        output_category="transformers",
        output_filename="llama_converted",
    )
    assert llama_out.args[0] == "llama_converted.safetensors"
    assert "Embedded tokenizers: tokenizer_json" in llama_out.args[1]
    llama_saved = transformers_dir / "llama_converted.safetensors"
    assert llama_saved.is_file()
    llama_tensors = _read_safetensors_uel(str(llama_saved))
    assert "lm_head.weight" in llama_tensors
    assert llama_tensors["lm_head.weight"].dtype == torch.bfloat16
    assert torch.equal(llama_tensors["lm_head.weight"], lm_head_bf16)
    assert llama_tensors["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float16
    assert torch.equal(llama_tensors["model.layers.0.self_attn.q_proj.weight"], q_orig)
    assert torch.equal(llama_tensors["model.layers.0.self_attn.k_proj.weight"], q_orig)
    assert "tokenizer_json" in llama_tensors
    tok = llama_tensors["tokenizer_json"]
    assert tok.dtype == torch.uint8
    from comfy.text_encoders.tokenizer import tokenizer_from_json

    loaded_tok = tokenizer_from_json(bytes(tok.tolist()))
    assert loaded_tok is not None

    # 4. qwen2 must NOT undergo RoPE un-permutation
    qwen2_path = unet_gguf_dir / "qwen2_test.gguf"
    _write_gguf(
        qwen2_path,
        "qwen2",
        [("blk.0.attn_q.weight", q_interleaved.numpy(), None, None)],
        kv_int={"qwen2.attention.head_count": 2, "qwen2.attention.head_count_kv": 2},
    )
    GGUFToSafetensorsConvert.execute(
        gguf_model="unet_gguf/qwen2_test.gguf",
        output_category="transformers",
        output_filename="qwen2_converted",
    )
    qwen2_tensors = _read_safetensors_uel(str(transformers_dir / "qwen2_converted.safetensors"))
    assert torch.equal(
        qwen2_tensors["model.layers.0.self_attn.q_proj.weight"], q_interleaved
    )

    # 5. Multi-part split GGUF auto-discovery & merge + missing-part fail-fast
    part1 = unet_gguf_dir / "splitmodel-00001-of-00002.gguf"
    part2 = unet_gguf_dir / "splitmodel-00002-of-00002.gguf"
    _write_gguf(
        part1,
        "qwen2",
        [("token_embd.weight", np.ones((4, 4), dtype=np.float16), None, None)],
        kv_int={"split.no": 0, "split.count": 2},
    )
    _write_gguf(
        part2,
        "qwen2",
        [("output_norm.weight", np.full((4,), 2.0, dtype=np.float16), None, None)],
        kv_int={"split.no": 1, "split.count": 2},
    )
    GGUFToSafetensorsConvert.execute(
        gguf_model="unet_gguf/splitmodel-00001-of-00002.gguf",
        output_category="transformers",
        output_filename="split_merged",
    )
    split_tensors = _read_safetensors_uel(str(transformers_dir / "split_merged.safetensors"))
    assert "model.embed_tokens.weight" in split_tensors
    assert "model.norm.weight" in split_tensors

    os.remove(part2)
    with pytest.raises(FileNotFoundError, match="splitmodel-00002-of-00002.gguf"):
        GGUFToSafetensorsConvert.execute(
            gguf_model="unet_gguf/splitmodel-00001-of-00002.gguf",
            output_category="transformers",
            output_filename="split_missing",
        )

    # 6. Companion mmproj merge: qwen2vl_merger (5D Conv3d + fused qkv), qwen3vl_merger, unknown fail-fast
    mmproj_q2 = unet_gguf_dir / "mmproj_qwen2vl.gguf"
    p0 = np.ones((4, 3, 2, 2), dtype=np.float16)
    p1 = np.full((4, 3, 2, 2), 3.0, dtype=np.float16)
    q_v = np.ones((2, 4), dtype=np.float16)
    k_v = np.full((2, 4), 2.0, dtype=np.float16)
    v_v = np.full((2, 4), 3.0, dtype=np.float16)
    _write_gguf(
        mmproj_q2,
        "clip",
        [
            ("v.patch_embd.weight", p0, None, None),
            ("v.patch_embd.weight.1", p1, None, None),
            ("v.blk.0.ln1.weight", np.ones((4,), dtype=np.float16), None, None),
            ("v.blk.0.attn_q.weight", q_v, None, None),
            ("v.blk.0.attn_k.weight", k_v, None, None),
            ("v.blk.0.attn_v.weight", v_v, None, None),
            ("v.blk.0.attn_out.weight", np.ones((4, 4), dtype=np.float16), None, None),
            ("v.post_ln.weight", np.ones((4,), dtype=np.float16), None, None),
            ("mm.0.weight", np.ones((4, 4), dtype=np.float16), None, None),
            ("mm.2.weight", np.ones((4, 4), dtype=np.float16), None, None),
        ],
        kv_str={"clip.projector_type": "qwen2vl_merger"},
    )
    GGUFToSafetensorsConvert.execute(
        gguf_model="unet_gguf/qwen2_test.gguf",
        output_category="transformers",
        output_filename="qwen2vl_merged",
        mmproj_gguf="unet_gguf/mmproj_qwen2vl.gguf",
    )
    q2vl_tensors = _read_safetensors_uel(str(transformers_dir / "qwen2vl_merged.safetensors"))
    assert tuple(q2vl_tensors["visual.patch_embed.proj.weight"].shape) == (4, 3, 2, 2, 2)
    assert tuple(q2vl_tensors["visual.blocks.0.attn.qkv.weight"].shape) == (6, 4)
    assert "visual.merger.ln_q.weight" in q2vl_tensors
    assert "visual.merger.mlp.0.weight" in q2vl_tensors
    assert "visual.merger.mlp.2.weight" in q2vl_tensors

    mmproj_q3 = unet_gguf_dir / "mmproj_qwen3vl.gguf"
    _write_gguf(
        mmproj_q3,
        "clip",
        [
            ("v.position_embd.weight", np.ones((4, 4), dtype=np.float16), None, None),
            ("v.blk.0.ffn_up.weight", np.ones((8, 4), dtype=np.float16), None, None),
            ("v.blk.0.ffn_down.weight", np.ones((4, 8), dtype=np.float16), None, None),
            ("v.post_ln.weight", np.ones((4,), dtype=np.float16), None, None),
            ("mm.0.weight", np.ones((4, 4), dtype=np.float16), None, None),
            ("mm.2.weight", np.ones((4, 4), dtype=np.float16), None, None),
            ("v.deepstack.0.ln.weight", np.ones((4,), dtype=np.float16), None, None),
            ("v.deepstack.0.fc1.weight", np.ones((4, 4), dtype=np.float16), None, None),
            ("v.deepstack.0.fc2.weight", np.ones((4, 4), dtype=np.float16), None, None),
        ],
        kv_str={"clip.projector_type": "qwen3vl_merger"},
    )
    GGUFToSafetensorsConvert.execute(
        gguf_model="unet_gguf/qwen2_test.gguf",
        output_category="transformers",
        output_filename="qwen3vl_merged",
        mmproj_gguf="unet_gguf/mmproj_qwen3vl.gguf",
    )
    q3vl_tensors = _read_safetensors_uel(str(transformers_dir / "qwen3vl_merged.safetensors"))
    assert "visual.pos_embed.weight" in q3vl_tensors
    assert "visual.blocks.0.mlp.linear_fc1.weight" in q3vl_tensors
    assert "visual.blocks.0.mlp.linear_fc2.weight" in q3vl_tensors
    assert "visual.merger.norm.weight" in q3vl_tensors
    assert "visual.merger.linear_fc1.weight" in q3vl_tensors
    assert "visual.merger.linear_fc2.weight" in q3vl_tensors
    assert "visual.deepstack_merger_list.0.norm.weight" in q3vl_tensors
    assert "visual.deepstack_merger_list.0.linear_fc1.weight" in q3vl_tensors
    assert "visual.deepstack_merger_list.0.linear_fc2.weight" in q3vl_tensors

    mmproj_unknown = unet_gguf_dir / "mmproj_unknown.gguf"
    _write_gguf(
        mmproj_unknown,
        "clip",
        [("v.post_ln.weight", np.ones((4,), dtype=np.float16), None, None)],
        kv_str={"clip.projector_type": "mystery_projector"},
    )
    with pytest.raises(ValueError, match="mystery_projector.*preserve_gguf"):
        GGUFToSafetensorsConvert.execute(
            gguf_model="unet_gguf/qwen2_test.gguf",
            output_category="transformers",
            output_filename="unknown_fail",
            mmproj_gguf="unet_gguf/mmproj_unknown.gguf",
        )
