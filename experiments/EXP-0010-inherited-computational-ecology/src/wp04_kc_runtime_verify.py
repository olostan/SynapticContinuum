"""Standalone teacher-free runtime acceptance test for WP04-KC portable artifacts.

Installs an import blocker forbidding mlx, mlx_lm, torch, transformers, and
huggingface_hub before loading and executing `sc_compiled_artifact_v1`.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.abc import MetaPathFinder

import numpy as np


FORBIDDEN_PREFIXES = ("mlx", "mlx_lm", "torch", "transformers", "huggingface_hub")


class _TeacherImportBlocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        for pref in FORBIDDEN_PREFIXES:
            if fullname == pref or fullname.startswith(pref + "."):
                raise ImportError(f"Teacher/ML framework import forbidden in teacher-free runtime: {fullname}")
        return None


def main() -> None:
    # Enforce hard isolation before importing anything else
    sys.meta_path.insert(0, _TeacherImportBlocker())

    parser = argparse.ArgumentParser(description="Verify teacher-free execution of WP04-KC portable artifact.")
    parser.add_argument("--artifact-dir", required=True, help="Path to sc_compiled_artifact_v1 directory")
    parser.add_argument("--n-episodes", type=int, default=8, help="Number of discovery sensory episodes to verify")
    args = parser.parse_args()

    from .wp04_kc_substrate import AsynchronousReceptiveField
    from .wp04_kc_task import build_hmcr_splits

    # Confirm blocker works
    blocked_ok = False
    try:
        __import__("mlx_lm")
    except ImportError:
        blocked_ok = True
    if not blocked_ok:
        raise RuntimeError("Import blocker failed to block mlx_lm")

    arf, manifest = AsynchronousReceptiveField.load_portable_artifact(args.artifact_dir)
    splits = build_hmcr_splits()
    eps = splits["compile_train"][: args.n_episodes]

    # Bit-exact determinism check across two independent runs
    run1_probs = []
    run2_probs = []
    idle_emissions = []
    max_state_abs = 0.0

    for ep in eps:
        obs = np.array(ep.obs_seq, dtype=np.float32)
        t1 = arf.run_episode(obs, idle_steps=ep.idle_steps)
        t2 = arf.run_episode(obs, idle_steps=ep.idle_steps)
        run1_probs.append(t1.probs)
        run2_probs.append(t2.probs)
        if ep.idle_steps > 0:
            idle_emissions.append(t1.idle_emissions_mean)
        max_state_abs = max(max_state_abs, float(np.max(np.abs(t1.pooled_states))))

    max_det_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(run1_probs, run2_probs)))

    # Local adaptation smoke check (no backprop, no teacher)
    live = arf.clone()
    obs0 = np.array(eps[0].obs_seq, dtype=np.float32)
    tr0 = live.run_episode(obs0, idle_steps=eps[0].idle_steps)
    update_norm = live.local_adapt_step(eps[0].oracle_y, tr0.probs)

    cert = {
        "teacher_free_certified": True,
        "forbidden_imports_blocked": list(FORBIDDEN_PREFIXES),
        "artifact_schema": manifest["schema_version"],
        "artifact_weights_bytes": manifest["weights_bytes"],
        "artifact_weights_sha256": manifest["weights_sha256"],
        "param_count": manifest["param_count"],
        "episodes_verified": len(eps),
        "determinism_max_abs_diff": max_det_diff,
        "max_state_abs": max_state_abs,
        "mean_idle_emissions": float(np.mean(idle_emissions)) if idle_emissions else 0.0,
        "local_adapt_update_norm": float(update_norm),
    }
    print(json.dumps(cert, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
