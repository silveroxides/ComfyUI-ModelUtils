import importlib
import csv
from io import StringIO
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "modelutils_analysis_tests"


def _load_module(name):
    if PACKAGE_NAME not in sys.modules:
        package = types.ModuleType(PACKAGE_NAME)
        package.__path__ = [str(REPO_ROOT)]
        sys.modules[PACKAGE_NAME] = package
    return importlib.import_module(f"{PACKAGE_NAME}.{name}")


@pytest.fixture(scope="module")
def analysis():
    return _load_module("nodes.model_analysis")


def _params(**overrides):
    params = {
        "cwb_similarity_alignment": False,
        "top_weight_differences": 3,
        "process_device": "cpu",
        "force_clear_cache": False,
        "exclude_patterns": "",
        "glob_patterns": False,
    }
    params.update(overrides)
    return params


def test_five_node_schema_contract(analysis):
    assert len(analysis.MODEL_ANALYSIS_NODES) == 5
    assert len({node.NODE_ID for node in analysis.MODEL_ANALYSIS_NODES}) == 5
    for node in analysis.MODEL_ANALYSIS_NODES:
        schema = node.define_schema()
        assert schema.category == "ModelUtils/Analysis"
        assert schema.description
        assert all(item.tooltip for item in schema.inputs)
        assert [item.id for item in schema.inputs[:3]] == [
            "execution_mode", "model_a", "model_b",
        ]
        assert schema.inputs[0].options == ["ANALYZE", "DOCUMENTATION ONLY"]
        assert "lazy_load" not in [item.id for item in schema.inputs]
        input_ids = [item.id for item in schema.inputs]
        assert input_ids[-3:] == ["exclude_patterns", "glob_patterns", "include_mode"]
        assert schema.inputs[-1].default is False
        if node in (analysis.LoRAModelAnalysis, analysis.EmbeddingModelAnalysis):
            assert input_ids[3] == "cwb_similarity_alignment"
        else:
            assert "cwb_similarity_alignment" not in input_ids
        assert not {
            "cwb_preset", "consensus_type", "alignment_threshold",
            "similarity_threshold", "power_alpha", "diversity_beta",
            "dynamic_similarity_contrast", "soft_comfort_bandpass",
            "position_weight", "preserve_common_prefix",
        } & set(input_ids)
        assert [item.display_name for item in schema.outputs] == [
            "comparison_report", "cwb_report", "documentation",
            "layerwise_metrics_csv", "layerwise_cwb_csv",
        ]


def test_documentation_mode_preserves_reports_and_returns_empty_csv(analysis):
    result = analysis.DiffusionModelAnalysis.execute(execution_mode="DOCUMENTATION ONLY")
    assert len(result.result) == 5
    assert "No comparison performed" in result[0]
    assert "No CWB analysis performed" in result[1]
    assert result[2].startswith("# Two-Model Similarity Analysis")
    assert result[3] == result[4] == ""


def test_raw_metrics_have_independent_expected_values(analysis):
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[1.0, 0.0], [5.0, 4.0]])
    raw, top = analysis._compute_raw(a, b, 2)
    metrics = analysis._metrics(raw)
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["mse"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt(2.0))
    assert metrics["max"] == pytest.approx(2.0)
    assert metrics["exact"] == pytest.approx(0.5)
    assert len(top) == 2
    assert {entry[1] for entry in top} == {1, 2}


def test_cwb_derived_metrics_have_independent_expected_values(analysis):
    a = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    values = analysis._compute_cwb(a, b, False).values()
    assert values["pair_mean"] == pytest.approx(0.5)
    assert values["pair_min"] == pytest.approx(0.0)
    assert values["pair_max"] == pytest.approx(1.0)
    assert values["mean_aff_a"] == pytest.approx((1.0 + 2 ** -0.5) / 2)
    assert values["mean_aff_b"] == pytest.approx((1.0 + 2 ** -0.5) / 2)
    assert values["median_aff_a"] == pytest.approx(0.5)
    assert values["median_aff_b"] == pytest.approx(0.5)
    assert values["alignment"] is None


def test_zero_constant_and_nonfinite_metrics_are_explicit(analysis):
    raw, _ = analysis._compute_raw(torch.zeros(3), torch.zeros(3), 0)
    metrics = analysis._metrics(raw)
    assert metrics["cosine"] == pytest.approx(1.0)
    assert metrics["pearson"] is None
    assert metrics["norm_ratio"] == pytest.approx(1.0)

    raw, _ = analysis._compute_raw(
        torch.tensor([1.0, float("nan"), float("inf")]),
        torch.tensor([2.0, 4.0, 5.0]),
        0,
    )
    metrics = analysis._metrics(raw)
    assert raw.finite == 1
    assert raw.nonfinite_a == 2
    assert metrics["coverage"] == pytest.approx(1 / 3)


def test_end_to_end_reports_and_topology_classification(monkeypatch, tmp_path, analysis):
    tensor_key = 'model.blocks.0.weight|"quoted",\nname'
    path_a = tmp_path / "a.safetensors"
    path_b = tmp_path / "b.safetensors"
    save_file({
        tensor_key: torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "only_a": torch.ones(1),
        "shape": torch.ones(2),
        "integer": torch.tensor([1, 2], dtype=torch.int64),
    }, str(path_a), metadata={"source": "a"})
    save_file({
        tensor_key: torch.tensor([[1.0, 0.0], [5.0, 4.0]]),
        "only_b": torch.ones(1),
        "shape": torch.ones(3),
        "integer": torch.tensor([1, 3], dtype=torch.int64),
    }, str(path_b), metadata={"source": "b"})
    paths = {"a": str(path_a), "b": str(path_b)}
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)
    processed = []
    async_calls = []
    original_mark_processed = analysis.MemoryEfficientSafeOpen.mark_processed
    original_async_stream = analysis.MemoryEfficientSafeOpen.async_stream

    def track_processed(loader, key):
        processed.append((loader.filename, key))
        return original_mark_processed(loader, key)

    def track_async_stream(loader, keys, **kwargs):
        async_calls.append((loader.filename, tuple(keys), kwargs))
        yield from original_async_stream(loader, keys, **kwargs)

    monkeypatch.setattr(analysis.MemoryEfficientSafeOpen, "mark_processed", track_processed)
    monkeypatch.setattr(analysis.MemoryEfficientSafeOpen, "async_stream", track_async_stream)

    result = analysis.DiffusionModelAnalysis.execute(
        model_a="a", model_b="b", execution_mode="ANALYZE", **_params()
    )
    comparison, cwb_report, documentation, metrics_csv, cwb_csv = result.result
    assert documentation.startswith("# Two-Model Similarity Analysis")
    assert comparison.startswith("# MODEL COMPARISON SUMMARY\n\n")
    assert "| Comparable floating tensors | 1 |" in comparison
    assert "| mae | 1 |" in comparison
    assert "| mse | 2 |" in comparison
    assert '| model.blocks.0.weight\\|"quoted",<br>name |' in comparison
    assert "| --- | --- |" in comparison
    metrics_rows = list(csv.DictReader(StringIO(metrics_csv)))
    cwb_rows = list(csv.DictReader(StringIO(cwb_csv)))
    assert len(metrics_rows) == len(cwb_rows) == 1
    assert metrics_rows[0]["key"] == cwb_rows[0]["key"] == tensor_key
    assert float(metrics_rows[0]["MAE"]) == 1
    assert float(metrics_rows[0]["RMSE"]) == pytest.approx(math.sqrt(2), rel=1e-5)
    assert metrics_rows[0]["dtype_A"] == metrics_rows[0]["dtype_B"] == "torch.float32"
    assert cwb_rows[0]["matched"] == "N/A"
    assert float(cwb_rows[0]["pair_cos_min"]) <= float(cwb_rows[0]["pair_cos_mean"]) <= float(cwb_rows[0]["pair_cos_max"])
    top_rows = comparison.split("## TOP SCALAR WEIGHT DIFFERENCES\n\n", 1)[1].split("\n\n", 1)[0].splitlines()[2:]
    assert len(top_rows) == 3
    assert [float(row.rsplit(" | ", 4)[2]) for row in top_rows] == [2, 2, 0]
    assert "[A ONLY] (1)" in comparison
    assert "[B ONLY] (1)" in comparison
    assert "[SHAPE MISMATCH] (1)" in comparison
    assert "[NON-FLOATING] (1)" in comparison
    assert "model.blocks.0 |" in comparison
    assert "CWB-DERIVED SIMILARITY SUMMARY" in cwb_report
    assert "merge weighting" in cwb_report
    assert "PRESET-IMPLIED CONTRIBUTIONS" not in cwb_report
    assert "Average contribution" not in cwb_report
    assert len(processed) == 4
    assert {key for _, key in processed} == {tensor_key, "integer"}
    assert len(async_calls) == 4
    assert all(len(call[1]) == 1 for call in async_calls)
    assert all(call[2]["batch_size"] == 1 for call in async_calls)
    assert all(call[2]["prefetch_batches"] == 1 for call in async_calls)
    assert not list(tmp_path.glob("**/*analysis*"))


def test_lora_cross_format_keys_compare_as_one_logical_pair(monkeypatch, tmp_path, analysis):
    path_a = tmp_path / "lora_a.safetensors"
    path_b = tmp_path / "lora_b.safetensors"
    save_file({
        "diffusion_model.foo.lora_A.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "diffusion_model.foo.lora_B.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }, str(path_a))
    save_file({
        "base_model.model.diffusion_model.foo.lora_down.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "base_model.model.diffusion_model.foo.lora_up.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }, str(path_b))
    paths = {"a": str(path_a), "b": str(path_b)}
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)
    processed = []
    async_calls = []
    original_mark_processed = analysis.MemoryEfficientSafeOpen.mark_processed
    original_async_stream = analysis.MemoryEfficientSafeOpen.async_stream

    def track_processed(loader, key):
        processed.append((loader.filename, key))
        return original_mark_processed(loader, key)

    def track_async_stream(loader, keys, **kwargs):
        async_calls.append((loader.filename, tuple(keys), kwargs))
        yield from original_async_stream(loader, keys, **kwargs)

    monkeypatch.setattr(analysis.MemoryEfficientSafeOpen, "mark_processed", track_processed)
    monkeypatch.setattr(analysis.MemoryEfficientSafeOpen, "async_stream", track_async_stream)

    comparison, cwb_report, metrics_csv, cwb_csv = analysis.ModelAnalysisLogic.execute(
        "a", "b", "loras", _params(), lora_mode=True,
    )
    assert "| Comparable floating tensors | 2 |" in comparison
    assert "[A ONLY] (0)" in comparison
    assert "[B ONLY] (0)" in comparison
    assert "foo.down |" in comparison
    assert "foo.up |" in comparison
    assert "foo.\\[down+up\\] |" in cwb_report
    assert [row["key"] for row in csv.DictReader(StringIO(metrics_csv))] == ["foo.down", "foo.up"]
    assert [row["key"] for row in csv.DictReader(StringIO(cwb_csv))] == ["foo.[down+up]"]
    assert len(processed) == 4
    assert len({entry for entry in processed}) == 4
    assert len(async_calls) == 2
    assert all(len(call[1]) == 2 for call in async_calls)


@pytest.mark.parametrize("patterns, glob_patterns, include_mode", [
    (r"^diffusion_model\.blocks\.4\.", False, False),
    (r"^diffusion_model\.blocks\.3\.", False, True),
    ("diffusion_model.blocks.3.*", True, True),
])
def test_excluded_lora_blocks_do_not_enter_metrics(
    monkeypatch, tmp_path, analysis, patterns, glob_patterns, include_mode,
):
    path_a = tmp_path / "lora_a.safetensors"
    path_b = tmp_path / "lora_b.safetensors"
    tensors_a = {}
    tensors_b = {}
    for block, value_a, value_b in ((3, 1.0, 2.0), (4, 10.0, 20.0)):
        prefix = f"diffusion_model.blocks.{block}.attn"
        tensors_a[f"{prefix}.lora_A.weight"] = torch.full((1, 2), value_a)
        tensors_a[f"{prefix}.lora_B.weight"] = torch.full((2, 1), value_a)
        tensors_b[f"{prefix}.lora_A.weight"] = torch.full((1, 2), value_b)
        tensors_b[f"{prefix}.lora_B.weight"] = torch.full((2, 1), value_b)
    save_file(tensors_a, str(path_a))
    save_file(tensors_b, str(path_b))
    paths = {"a": str(path_a), "b": str(path_b)}
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)

    comparison, cwb_report, metrics_csv, cwb_csv = analysis.ModelAnalysisLogic.execute(
        "a", "b", "loras",
        _params(exclude_patterns=patterns, glob_patterns=glob_patterns, include_mode=include_mode),
        lora_mode=True,
    )

    assert "| Comparable floating tensors | 2 |" in comparison
    assert "| Excluded A tensors | 2 |" in comparison
    assert "| Excluded B tensors | 2 |" in comparison
    layerwise = comparison.split("LAYERWISE TENSOR METRICS", 1)[1].split(
        "TOP SCALAR WEIGHT DIFFERENCES", 1
    )[0]
    assert "blocks\\_3\\_" in layerwise
    assert "blocks\\_4\\_" not in layerwise
    assert "blocks\\_4\\_" not in cwb_report
    assert all("blocks_3_" in row["key"] for row in csv.DictReader(StringIO(metrics_csv)))
    assert all("blocks_3_" in row["key"] for row in csv.DictReader(StringIO(cwb_csv)))


@pytest.mark.parametrize("patterns, glob_patterns, expected_keys", [
    (r"^blocks\.0\.", False, ["blocks.0.weight"]),
    ("blocks.0.*", True, ["blocks.0.weight"]),
    ("", False, []),
    ("no_such_layer", True, []),
])
def test_include_filter_limits_analysis_inventory(
    monkeypatch, tmp_path, analysis, patterns, glob_patterns, expected_keys,
):
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    for name, value in (("a", 1.0), ("b", 2.0)):
        save_file({
            "blocks.0.weight": torch.full((2, 2), value),
            "blocks.1.weight": torch.full((2, 2), value),
            f"only_{name}.weight": torch.full((2, 2), value),
        }, paths[name])
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)
    streamed = []
    original_stream = analysis.MemoryEfficientSafeOpen.async_stream

    def stream(handler, keys, *args, **kwargs):
        streamed.extend(keys)
        return original_stream(handler, keys, *args, **kwargs)

    monkeypatch.setattr(analysis.MemoryEfficientSafeOpen, "async_stream", stream)
    analysis.ModelAnalysisLogic.execute(
        "a", "b", "diffusion_models",
        _params(exclude_patterns=patterns, glob_patterns=glob_patterns, include_mode=True),
    )
    assert sorted(streamed) == sorted(expected_keys * 2)


def test_diffusion_analysis_decodes_int8_tensorwise_and_skips_sidecars(
    monkeypatch, tmp_path, analysis,
):
    prefix = "model.diffusion_model.layer"
    quant = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    save_file({
        f"{prefix}.weight": torch.tensor([1, 2], dtype=torch.int8),
        f"{prefix}.weight_scale": torch.tensor(2.0),
        f"{prefix}.comfy_quant": quant,
        "dense.weight": torch.tensor([2.0, 4.0]),
    }, paths["a"])
    save_file({
        f"{prefix}.weight": torch.tensor([3, 6], dtype=torch.int8),
        f"{prefix}.weight_scale": torch.tensor(2.0),
        f"{prefix}.comfy_quant": quant,
        "dense.weight": torch.tensor([4.0, 8.0]),
    }, paths["b"])
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)
    streamed = []
    original_stream = analysis.MemoryEfficientSafeOpen.async_stream

    def track_stream(handler, keys, *args, **kwargs):
        streamed.append((handler.filename, tuple(keys)))
        return original_stream(handler, keys, *args, **kwargs)

    monkeypatch.setattr(analysis.MemoryEfficientSafeOpen, "async_stream", track_stream)
    _, _, metrics_csv, _ = analysis.ModelAnalysisLogic.execute(
        "a", "b", "diffusion_models", _params(),
    )

    rows = {row["key"]: row for row in csv.DictReader(StringIO(metrics_csv))}
    assert set(rows) == {"layer.weight", "dense.weight"}
    assert float(rows["layer.weight"]["MAE"]) == pytest.approx(6.0)
    assert float(rows["dense.weight"]["MAE"]) == pytest.approx(3.0)
    for path, keys in streamed:
        if path.endswith("a.safetensors") or path.endswith("b.safetensors"):
            if f"{prefix}.weight" in keys:
                assert f"{prefix}.weight_scale" in keys
                assert f"{prefix}.comfy_quant" in keys
    assert sum(f"{prefix}.weight" in keys or "dense.weight" in keys for _, keys in streamed) == 4


@pytest.mark.parametrize("prefixed_input", ["a", "b"])
def test_diffusion_analysis_matches_prefixed_and_bare_layers(
    monkeypatch, tmp_path, analysis, prefixed_input,
):
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    prefix = "model.diffusion_model."
    for name in ("a", "b"):
        key = f"{prefix if name == prefixed_input else ''}layer.weight"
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
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)

    _, _, metrics_csv, _ = analysis.ModelAnalysisLogic.execute(
        "a", "b", "diffusion_models", _params(),
    )
    rows = list(csv.DictReader(StringIO(metrics_csv)))
    assert [row["key"] for row in rows] == ["layer.weight"]
    assert float(rows[0]["MAE"]) == pytest.approx(3.0)


def test_diffusion_analysis_rejects_duplicate_prefix_variants(monkeypatch, tmp_path, analysis):
    paths = {name: str(tmp_path / f"{name}.safetensors") for name in ("a", "b")}
    save_file({
        "layer.weight": torch.ones(2),
        "model.diffusion_model.layer.weight": torch.ones(2),
    }, paths["a"])
    save_file({"layer.weight": torch.ones(2)}, paths["b"])
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)
    with pytest.raises(ValueError, match="duplicate diffusion layer 'layer.weight'"):
        analysis.ModelAnalysisLogic.execute("a", "b", "diffusion_models", _params())


@pytest.mark.parametrize(
    ("model_type", "stem"),
    [
        ("text_encoders", "model.layers.0.self_attn.q_proj"),
        ("checkpoints", "model.diffusion_model.layer"),
        ("embeddings", "emb.layer"),
    ],
)
def test_non_diffusion_analysis_decodes_quantized_and_preserves_keys(
    monkeypatch, tmp_path, analysis, model_type, stem,
):
    quant = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
    paths = {name: str(tmp_path / f"{model_type}_{name}.safetensors") for name in ("a", "b")}
    save_file({
        f"{stem}.weight": torch.tensor([1, 2], dtype=torch.int8),
        f"{stem}.weight_scale": torch.tensor(2.0),
        f"{stem}.comfy_quant": quant,
        "dense.weight": torch.tensor([2.0, 4.0]),
    }, paths["a"])
    save_file({
        f"{stem}.weight": torch.tensor([3, 6], dtype=torch.int8),
        f"{stem}.weight_scale": torch.tensor(2.0),
        f"{stem}.comfy_quant": quant,
        "dense.weight": torch.tensor([4.0, 8.0]),
    }, paths["b"])
    monkeypatch.setattr(analysis.folder_paths, "get_full_path", lambda _, name: paths[name])
    monkeypatch.setattr(analysis, "prepare_for_large_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "cleanup_after_operation", lambda: None)

    _, _, metrics_csv, _ = analysis.ModelAnalysisLogic.execute(
        "a", "b", model_type, _params(),
    )

    rows = {row["key"]: row for row in csv.DictReader(StringIO(metrics_csv))}
    assert set(rows) == {f"{stem}.weight", "dense.weight"}
    assert float(rows[f"{stem}.weight"]["MAE"]) == pytest.approx(6.0)
    assert float(rows["dense.weight"]["MAE"]) == pytest.approx(3.0)


def test_embedding_similarity_alignment_is_explicit_opt_in(analysis):
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    b = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    aligned = analysis._compute_cwb(a, b, True).values()
    indexed = analysis._compute_cwb(a, b, False).values()
    assert aligned["alignment"] == pytest.approx(1.0)
    assert aligned["alignment_gain"] == pytest.approx(1.0)
    assert indexed["pair_mean"] == pytest.approx(0.0)
    assert indexed["alignment"] is None


def test_cuda_oom_retries_once_on_cpu(monkeypatch, analysis):
    calls = []

    def fake_compute(a, b, device, allow_alignment, top_count):
        calls.append(device)
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("synthetic CUDA out of memory")
        return analysis.RawStats(finite=1, total=1), analysis.CWBStats(), []

    monkeypatch.setattr(analysis, "_compute_pair_on_device", fake_compute)
    monkeypatch.setattr(analysis, "_release_cuda_oom", lambda: None)
    result = analysis._analyze_with_fallback(
        "layer", torch.ones(1), torch.ones(1), "cuda", False, 1,
    )
    assert calls == ["cuda", "cpu"]
    assert result[-1] is True


def test_non_oom_error_is_not_retried(monkeypatch, analysis):
    calls = []

    def fake_compute(*args):
        calls.append(args[2])
        raise RuntimeError("unrelated failure")

    monkeypatch.setattr(analysis, "_compute_pair_on_device", fake_compute)
    with pytest.raises(RuntimeError, match="unrelated failure"):
        analysis._analyze_with_fallback(
            "layer", torch.ones(1), torch.ones(1), "cuda", False, 1,
        )
    assert calls == ["cuda"]


def test_failed_cpu_retry_names_layer_and_chains_oom(monkeypatch, analysis):
    def fake_compute(a, b, device, allow_alignment, top_count):
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("synthetic CUDA out of memory")
        raise ValueError("CPU calculation failed")

    monkeypatch.setattr(analysis, "_compute_pair_on_device", fake_compute)
    monkeypatch.setattr(analysis, "_release_cuda_oom", lambda: None)
    with pytest.raises(RuntimeError, match="CPU fallback failed while analyzing 'named.layer'") as caught:
        analysis._analyze_with_fallback(
            "named.layer", torch.ones(1), torch.ones(1), "cuda", False, 1,
        )
    assert isinstance(caught.value.__cause__, torch.cuda.OutOfMemoryError)


@pytest.mark.parametrize("shape", [(13, 5), (41,)])
def test_chunked_analysis_matches_unchunked_exact(monkeypatch, analysis, shape):
    torch.manual_seed(7)
    a = torch.randn(shape)
    b = a + torch.randn(shape) * 0.25
    if len(shape) == 2:
        b[3, 2] = float("nan")
    raw_full, cwb_full, top_full = analysis._compute_pair_on_device(a, b, "cpu", False, 5)
    monkeypatch.setattr(analysis, "_ANALYSIS_CHUNK_ELEMENTS", 12)
    raw_chunked, cwb_chunked, top_chunked = analysis._compute_pair_on_device(a, b, "cpu", False, 5)

    assert analysis._metrics(raw_chunked) == pytest.approx(analysis._metrics(raw_full), rel=1e-5, abs=1e-5)
    assert cwb_chunked.values() == pytest.approx(cwb_full.values(), rel=1e-5, abs=1e-5)
    assert [idx for _, idx, _, _ in top_chunked] == [idx for _, idx, _, _ in top_full]
    assert [val for val, _, _, _ in top_chunked] == pytest.approx([val for val, _, _, _ in top_full])
