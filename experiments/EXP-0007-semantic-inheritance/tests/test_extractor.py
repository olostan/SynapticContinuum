"""Tests for MLX offline feature extractor (Qwen/Qwen3-0.6B)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.extractor import extract_features_for_descriptions


def test_qwen3_06b_extraction_and_parity(tmp_path):
    descs = [
        "Entity: a small agile creature with quick paws. Surface: a narrow wet glass ledge high up.",
        "Entity: a tall thin glass vessel. Surface: a wide sturdy wooden table.",
    ]
    res = extract_features_for_descriptions(
        model_id="Qwen/Qwen3-0.6B",
        descriptions=descs,
        layer_fractions=(0.25, 0.50, 0.90),
        pooling_modes=("last_token", "mean_pool"),
        cache_dir=tmp_path,
        verify_forward_parity=True,
    )
    assert res["provenance"]["parity_max_diff"] == 0.0
    assert res["provenance"]["hidden_size"] == 1024
    assert res["provenance"]["num_layers"] == 28
    for k, diag in res["diagnostics"].items():
        assert diag["nan_or_inf"] == 0, f"NaN/Inf in {k}"
        assert diag["norm_mean"] > 0.0, f"Zero norm in {k}"
        if k != "embed::last_token":
            assert diag["centered_pairwise_cos"] < 0.99, f"Collapsed representation in {k}"

    # Verify cache hit works
    res2 = extract_features_for_descriptions(
        model_id="Qwen/Qwen3-0.6B",
        descriptions=descs,
        layer_fractions=(0.25, 0.50, 0.90),
        pooling_modes=("last_token", "mean_pool"),
        cache_dir=tmp_path,
    )
    assert res2["cache_hit"] is True
    assert res2["provenance"]["revision"] != ""

    # Verify stale/tampered cache metadata is rejected
    import json, pytest
    meta_path = Path(res2["cache_path"]).with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text())
    meta["provenance"]["revision"] = "tampered_revision"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Stale/mismatched cache metadata"):
        extract_features_for_descriptions(
            model_id="Qwen/Qwen3-0.6B",
            descriptions=descs,
            layer_fractions=(0.25, 0.50, 0.90),
            pooling_modes=("last_token", "mean_pool"),
            cache_dir=tmp_path,
        )
