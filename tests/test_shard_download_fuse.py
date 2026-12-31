import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import types

import folder_paths
import pytest
import torch
from unifiedefficientloader import MemoryEfficientSafeOpen

_NODES_DIR = Path(__file__).resolve().parents[1] / "nodes"
_PKG_NAME = "_modelutils_nodes_pkg"
if _PKG_NAME not in sys.modules:
    _pkg = types.ModuleType(_PKG_NAME)
    _pkg.__path__ = [str(_NODES_DIR)]
    sys.modules[_PKG_NAME] = _pkg

artifact_paths = importlib.import_module(f"{_PKG_NAME}.artifact_paths")
shard_download_fuse = importlib.import_module(f"{_PKG_NAME}.shard_download_fuse")
atomic_uel_writer = importlib.import_module(f"{_PKG_NAME}.uel_io").atomic_uel_writer
storage_dtype_code = importlib.import_module(
    f"{_PKG_NAME}.quantization_guard"
).storage_dtype_code


def _write_test_shard(path: str, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with atomic_uel_writer(path, metadata=metadata) as writer:
        for key, tensor in tensors.items():
            writer.write(key, tensor.cpu().contiguous())


def _assert_schema_and_tooltips(node_cls, expected_id: str) -> None:
    schema = node_cls.define_schema()
    assert schema.node_id == expected_id
    assert schema.category == "ModelUtils/Conversion"
    assert schema.description and len(schema.description.strip()) > 20
    assert len(schema.inputs) == 7
    assert len(schema.outputs) == 2
    for inp in schema.inputs:
        assert inp.tooltip and len(inp.tooltip.strip()) > 10
    for out in schema.outputs:
        assert out.tooltip and len(out.tooltip.strip()) > 10


def test_diffusers_shard_download_and_fuse_contract(tmp_path, monkeypatch):
    _assert_schema_and_tooltips(
        shard_download_fuse.DiffusersShardDownloadAndFuse,
        "DiffusersShardDownloadAndFuse",
    )

    models_dir = tmp_path / "models"
    user_extra_dir = tmp_path / "user_extra_diffusers"
    user_extra_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    monkeypatch.setattr(folder_paths, "models_dir", str(models_dir))
    saved_map = dict(folder_paths.folder_names_and_paths)
    monkeypatch.setitem(
        folder_paths.folder_names_and_paths,
        "diffusers",
        ([str(user_extra_dir)], {".safetensors"}),
    )

    remote_root = tmp_path / "fake_hf_diffusers"
    remote_root.mkdir()
    (remote_root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "TestPipeline",
                "transformer": ["diffusers", "TestTransformer"],
                "vae": ["diffusers", "AutoencoderKL"],
                "tokenizer": ["transformers", "T5Tokenizer"],
                "text_encoder": ["transformers", "T5EncoderModel"],
            }
        ),
        encoding="utf-8",
    )

    shard1_tensors = {
        "blocks.0.weight": torch.tensor([[1, -2, 3, -4]], dtype=torch.int8),
        "blocks.0.scale": torch.tensor([0.25, 0.5], dtype=torch.bfloat16),
    }
    shard2_tensors = {
        "blocks.1.weight": torch.tensor([[10, 20, 30, 40]], dtype=torch.uint8),
        "blocks.1.bias": torch.tensor([1.5, -0.5], dtype=torch.bfloat16),
    }
    _write_test_shard(
        str(remote_root / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors"),
        shard1_tensors,
        metadata={
            "_quantization_metadata": json.dumps(
                {"format_version": "1.0", "layers": {"blocks.0": {"format": "int8"}}}
            )
        },
    )
    _write_test_shard(
        str(remote_root / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors"),
        shard2_tensors,
        metadata={
            "_quantization_metadata": json.dumps(
                {"format_version": "1.0", "layers": {"blocks.1": {"format": "uint8"}}}
            )
        },
    )
    (
        remote_root / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    ).write_text(
        json.dumps(
            {
                "weight_map": {
                    "blocks.0.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
                    "blocks.0.scale": "diffusion_pytorch_model-00001-of-00002.safetensors",
                    "blocks.1.weight": "diffusion_pytorch_model-00002-of-00002.safetensors",
                    "blocks.1.bias": "diffusion_pytorch_model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    (remote_root / "transformer" / "config.json").write_text("{}", encoding="utf-8")

    fake_repo_files = [
        "model_index.json",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "tokenizer/tokenizer.json",
        "tokenizer_2/tokenizer.json",
        "text_encoder/model.safetensors",
        "text_encoder_2/model.safetensors",
        "scheduler/scheduler_config.json",
        "safety_checker/model.safetensors",
        "feature_extractor/preprocessor_config.json",
    ]
    downloaded_files: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id, revision="main", token=None):
            return list(fake_repo_files)

    def _fake_hf_hub_download(
        repo_id,
        filename,
        revision="main",
        token=None,
        local_dir=None,
    ):
        downloaded_files.append(filename)
        src = remote_root / filename
        if local_dir is None:
            return str(src)
        dst = os.path.join(local_dir, *filename.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return dst

    monkeypatch.setattr(shard_download_fuse, "HfApi", _FakeHfApi)
    monkeypatch.setattr(shard_download_fuse, "hf_hub_download", _fake_hf_hub_download)

    result = shard_download_fuse.DiffusersShardDownloadAndFuse.execute(
        repo_id="org/test-diffusers-model",
        output_filename="fused_demo",
        keep_shards=False,
    )
    output_path, status_report = result.args

    assert os.path.isfile(output_path)
    assert "Fused 2 shard(s) (4 tensors)" in status_report

    # Non-diffusion components must never be downloaded.
    for skipped_prefix in (
        "vae/",
        "tokenizer/",
        "tokenizer_2/",
        "text_encoder/",
        "text_encoder_2/",
        "scheduler/",
        "safety_checker/",
        "feature_extractor/",
    ):
        assert not any(f.startswith(skipped_prefix) for f in downloaded_files)

    # Intermediate shard staging directory must be removed when keep_shards=False.
    staging_dir = models_dir / "diffusers" / "_shards" / "fused_demo"
    assert not staging_dir.exists()

    # User extra_model_paths entry must be preserved alongside canonical folder.
    registered_paths = folder_paths.folder_names_and_paths["diffusers"][0]
    norm_registered = [os.path.normcase(os.path.realpath(p)) for p in registered_paths]
    assert os.path.normcase(os.path.realpath(str(user_extra_dir))) in norm_registered
    assert os.path.normcase(os.path.realpath(str(models_dir / "diffusers"))) in norm_registered

    # Verify byte-exact preservation of I8, U8, and BF16 tensors and merged quant metadata.
    with MemoryEfficientSafeOpen(output_path, low_memory=True) as reader:
        assert storage_dtype_code(reader, "blocks.0.weight") == "I8"
        assert storage_dtype_code(reader, "blocks.1.weight") == "U8"
        assert storage_dtype_code(reader, "blocks.0.scale") == "BF16"
        assert storage_dtype_code(reader, "blocks.1.bias") == "BF16"
        assert torch.equal(reader.get_tensor("blocks.0.weight"), shard1_tensors["blocks.0.weight"])
        assert torch.equal(reader.get_tensor("blocks.1.weight"), shard2_tensors["blocks.1.weight"])
        assert torch.equal(reader.get_tensor("blocks.0.scale"), shard1_tensors["blocks.0.scale"])
        assert torch.equal(reader.get_tensor("blocks.1.bias"), shard2_tensors["blocks.1.bias"])
        quant_meta = json.loads(reader.metadata()["_quantization_metadata"])
        assert set(quant_meta["layers"].keys()) == {"blocks.0", "blocks.1"}

    if "diffusers" not in saved_map:
        folder_paths.folder_names_and_paths.pop("diffusers", None)


def test_transformers_shard_download_and_fuse_contract(tmp_path, monkeypatch):
    _assert_schema_and_tooltips(
        shard_download_fuse.TransformersShardDownloadAndFuse,
        "TransformersShardDownloadAndFuse",
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    monkeypatch.setattr(folder_paths, "models_dir", str(models_dir))

    saved_has_transformers = "transformers" in folder_paths.folder_names_and_paths
    if saved_has_transformers:
        monkeypatch.delitem(folder_paths.folder_names_and_paths, "transformers")

    local_shards = tmp_path / "local_tx_shards"
    shard_a = local_shards / "model-00001-of-00002.safetensors"
    shard_b = local_shards / "model-00002-of-00002.safetensors"
    t_i8 = torch.tensor([[-8, 0, 7, 127]], dtype=torch.int8)
    t_u8 = torch.tensor([[0, 64, 128, 255]], dtype=torch.uint8)
    t_bf16 = torch.tensor([0.125, -2.0], dtype=torch.bfloat16)

    _write_test_shard(str(shard_a), {"enc.0.weight": t_i8, "enc.0.scale": t_bf16})
    _write_test_shard(str(shard_b), {"enc.1.weight": t_u8})
    (local_shards / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "enc.0.weight": "model-00001-of-00002.safetensors",
                    "enc.0.scale": "model-00001-of-00002.safetensors",
                    "enc.1.weight": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    result = shard_download_fuse.TransformersShardDownloadAndFuse.execute(
        repo_id="",
        output_filename="my_encoder",
        local_shard_dir=str(local_shards),
        keep_shards=False,
    )
    output_path, status_report = result.args

    assert os.path.isfile(output_path)
    assert "Fused 2 shard(s) (3 tensors)" in status_report
    assert not shard_a.exists()
    assert not shard_b.exists()

    # Verify folder registration and dual-folder listing/resolution contract.
    assert "transformers" in folder_paths.folder_names_and_paths
    dual_list = artifact_paths.list_dual_folder_models("text_encoders", "transformers")
    assert "transformers/my_encoder.safetensors" in dual_list
    resolved = artifact_paths.resolve_dual_folder_model(
        "transformers/my_encoder.safetensors",
        "text_encoders",
        "transformers",
    )
    assert os.path.normcase(os.path.realpath(resolved)) == os.path.normcase(
        os.path.realpath(output_path)
    )
    with pytest.raises(ValueError):
        artifact_paths.resolve_dual_folder_model(
            "transformers/../../escape.safetensors",
            "text_encoders",
            "transformers",
        )
    with pytest.raises(ValueError):
        artifact_paths.canonical_model_directory_path("transformers", ".")

    with MemoryEfficientSafeOpen(output_path, low_memory=True) as reader:
        assert storage_dtype_code(reader, "enc.0.weight") == "I8"
        assert storage_dtype_code(reader, "enc.1.weight") == "U8"
        assert storage_dtype_code(reader, "enc.0.scale") == "BF16"
        assert torch.equal(reader.get_tensor("enc.0.weight"), t_i8)
        assert torch.equal(reader.get_tensor("enc.1.weight"), t_u8)
        assert torch.equal(reader.get_tensor("enc.0.scale"), t_bf16)

    if not saved_has_transformers:
        folder_paths.folder_names_and_paths.pop("transformers", None)
