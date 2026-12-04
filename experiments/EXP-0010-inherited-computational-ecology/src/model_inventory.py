"""Local HuggingFace cache inventory and provenance verification (zero downloads)."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


DEFAULT_HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")

# Predeclared local cached models eligible for WP01-A (no downloads allowed)
WP01_A_MODEL_REGISTRY: Dict[str, str] = {
    "qwen3_0.6b": "models--Qwen--Qwen3-0.6B",
    "qwen3_5_9b_4bit": "models--mlx-community--Qwen3.5-9B-MLX-4bit",
    "qwen3_5_27b_4bit": "models--mlx-community--Qwen3.5-27B-4bit",
}


@dataclass(frozen=True)
class ModelProvenance:
    alias: str
    cache_dir_name: str
    snapshot_id: str
    snapshot_path: str
    model_type: str
    architectures: List[str]
    num_layers: int
    hidden_size: int
    layer_types: Optional[Dict[str, int]]
    quantized: bool
    quantization_bits: Optional[int]
    total_size_bytes: int
    config_sha256: str
    tokenizer_config_sha256: Optional[str]
    tokenizer_json_sha256: Optional[str]
    weights_index_sha256: Optional[str]
    weight_files_count: int


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_cached_model(alias: str, hub_dir: str = DEFAULT_HF_HUB) -> ModelProvenance:
    if alias not in WP01_A_MODEL_REGISTRY:
        raise ValueError(f"Unknown model alias {alias!r}. Known: {sorted(WP01_A_MODEL_REGISTRY)}")
    cache_dir_name = WP01_A_MODEL_REGISTRY[alias]
    snap_glob = os.path.join(hub_dir, cache_dir_name, "snapshots", "*")
    snaps = sorted(glob.glob(snap_glob))
    if not snaps:
        raise FileNotFoundError(
            f"Cached snapshot not found for {alias} at {snap_glob}. Downloads are forbidden."
        )
    snap_path = snaps[-1]
    snap_id = os.path.basename(snap_path)
    cfg_path = os.path.join(snap_path, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing config.json in {snap_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tc = cfg.get("text_config", cfg)
    model_type = cfg.get("model_type") or tc.get("model_type") or "unknown"
    architectures = list(cfg.get("architectures") or [])
    num_layers = int(tc["num_hidden_layers"])
    hidden_size = int(tc["hidden_size"])
    raw_lt = tc.get("layer_types")
    layer_types = dict(Counter(raw_lt)) if raw_lt else None

    q_cfg = cfg.get("quantization") or cfg.get("quantization_config")
    quantized = bool(q_cfg)
    q_bits = int(q_cfg["bits"]) if isinstance(q_cfg, dict) and "bits" in q_cfg else None

    total_bytes = 0
    weight_files = 0
    for root, _, fns in os.walk(snap_path):
        for fn in fns:
            fp = os.path.join(root, fn)
            total_bytes += os.path.getsize(fp)
            if fn.endswith(".safetensors"):
                weight_files += 1

    tok_cfg_path = os.path.join(snap_path, "tokenizer_config.json")
    tok_json_path = os.path.join(snap_path, "tokenizer.json")
    idx_path = os.path.join(snap_path, "model.safetensors.index.json")
    single_wt = os.path.join(snap_path, "model.safetensors")

    weights_index_sha: Optional[str] = None
    if os.path.isfile(idx_path):
        weights_index_sha = sha256_file(idx_path)
    elif os.path.isfile(single_wt):
        # Single-shard model (e.g. Qwen3-0.6B): hash its safetensors header (first 64 KiB)
        h = hashlib.sha256()
        with open(single_wt, "rb") as f:
            h.update(f.read(65536))
        weights_index_sha = f"header64k:{h.hexdigest()}"

    return ModelProvenance(
        alias=alias,
        cache_dir_name=cache_dir_name,
        snapshot_id=snap_id,
        snapshot_path=snap_path,
        model_type=model_type,
        architectures=architectures,
        num_layers=num_layers,
        hidden_size=hidden_size,
        layer_types=layer_types,
        quantized=quantized,
        quantization_bits=q_bits,
        total_size_bytes=total_bytes,
        config_sha256=sha256_file(cfg_path),
        tokenizer_config_sha256=sha256_file(tok_cfg_path) if os.path.isfile(tok_cfg_path) else None,
        tokenizer_json_sha256=sha256_file(tok_json_path) if os.path.isfile(tok_json_path) else None,
        weights_index_sha256=weights_index_sha,
        weight_files_count=weight_files,
    )


def collect_host_provenance() -> Dict[str, object]:
    def _sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    def _git(args: List[str]) -> str:
        try:
            return subprocess.check_output(["git"] + args, text=True).strip()
        except Exception:
            return "unknown"

    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    try:
        import mlx.core as mx  # type: ignore

        versions["mlx"] = str(getattr(mx, "__version__", "unknown"))
    except Exception:
        versions["mlx"] = "missing"
    for pkg in ("mlx_lm", "transformers", "numpy", "yaml"):
        try:
            m = __import__(pkg)
            versions[pkg] = str(getattr(m, "__version__", "installed"))
        except Exception:
            versions[pkg] = "missing"

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "cpu_cores": int(_sysctl("hw.ncpu")) if _sysctl("hw.ncpu").isdigit() else None,
        "mem_bytes": int(_sysctl("hw.memsize")) if _sysctl("hw.memsize").isdigit() else None,
        "git_sha": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "packages": versions,
    }


def inventory_all_wp01_a_models(hub_dir: str = DEFAULT_HF_HUB) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for alias in WP01_A_MODEL_REGISTRY:
        try:
            out[alias] = asdict(resolve_cached_model(alias, hub_dir=hub_dir))
        except FileNotFoundError as exc:
            out[alias] = {"alias": alias, "status": "missing", "error": str(exc)}
    return out


if __name__ == "__main__":
    payload = {
        "host": collect_host_provenance(),
        "models": inventory_all_wp01_a_models(),
    }
    print(json.dumps(payload, indent=2))
