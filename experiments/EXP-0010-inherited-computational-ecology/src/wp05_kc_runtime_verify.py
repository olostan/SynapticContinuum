"""Isolated teacher-free runtime verifier + real shared-episode C++20 CLI parity check."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict

import numpy as np

from .wp05_kc_cpp_bridge import DEFAULT_WP05_CLI
from .wp05_kc_laws import NativeLawField


BLOCKED_MODULES = ("mlx", "mlx_lm", "torch", "transformers", "huggingface_hub")


def certify_artifact_teacher_free_and_cpp_parity(
    artifact_dir: str,
    shared_episode_obs: np.ndarray,
    idle_steps: int = 0,
    cli_path: str = DEFAULT_WP05_CLI,
) -> Dict[str, Any]:
    """Certify a saved sc_compiled_artifact_v2 in:
      1. Isolated Python subprocess blocking all teacher/LLM libraries.
      2. Standalone zero-Python C++20 CLI (`build/wp05_kc_cli`) on the EXACT same episode.
    """
    exp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as tmpd:
        obs_bin = os.path.join(tmpd, "shared_episode_obs.bin")
        obs_f32 = np.ascontiguousarray(shared_episode_obs, dtype=np.float32)
        obs_f32.tofile(obs_bin)

        # 1. Isolated Python subprocess blocking MLX/torch/transformers/HF
        py_script = f"""
import importlib.abc, json, sys, numpy as np
BLOCKED = {list(BLOCKED_MODULES)!r}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ImportError(f"Blocked teacher/ML module in native runtime: {{fullname}}")
        return None
sys.meta_path.insert(0, Blocker())
sys.path.insert(0, {exp_root!r})
from src.wp05_kc_laws import NativeLawField
field, man = NativeLawField.load_portable_artifact({artifact_dir!r})
obs = np.fromfile({obs_bin!r}, dtype=np.float32).reshape(-1, field.config.obs_dim)
tr1 = field.run_episode(obs, idle_steps={int(idle_steps)})
tr2 = field.run_episode(obs, idle_steps={int(idle_steps)})
det_diff = float(max(np.max(np.abs(tr1.probs - tr2.probs)), np.max(np.abs(tr1.final_state - tr2.final_state))))
f_ro = field.clone(); f_ro.run_episode(obs, idle_steps={int(idle_steps)}); upd_ro = f_ro.local_adapt_step(tr1.probs, 0, mode="readout_only")
f_int = field.clone(); f_int.run_episode(obs, idle_steps={int(idle_steps)}); upd_int = f_int.local_adapt_step(tr1.probs, 0, mode="internal_only")
f_full = field.clone(); f_full.run_episode(obs, idle_steps={int(idle_steps)}); upd_full = f_full.local_adapt_step(tr1.probs, 0, mode="full_local")
print(json.dumps({{
    "teacher_free_certified": True,
    "law_name": field.config.law_name,
    "law_type": field.config.law_type,
    "num_units": field.config.num_units,
    "param_count": field.param_count(),
    "det_diff": det_diff,
    "probs": [float(x) for x in tr1.probs],
    "state_l2": float(np.linalg.norm(tr1.final_state)),
    "idle_mean": float(tr1.idle_emissions_mean),
    "adapt_norm_readout_only": float(upd_ro),
    "adapt_norm_internal_only": float(upd_int),
    "adapt_norm_full_local": float(upd_full),
}}))
"""
        res_py = subprocess.run(
            [sys.executable, "-c", py_script],
            capture_output=True,
            text=True,
            check=True,
        )
        py_info = json.loads(res_py.stdout.strip().splitlines()[-1])

        # 2. Standalone zero-Python C++20 CLI on the EXACT same weights.bin + shared_episode_obs.bin
        weights_bin = os.path.join(artifact_dir, "weights.bin")
        res_cpp = subprocess.run(
            [
                cli_path,
                str(py_info["law_type"]),
                str(py_info["num_units"]),
                weights_bin,
                obs_bin,
                str(int(idle_steps)),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cpp_info = json.loads(res_cpp.stdout.strip().splitlines()[-1])

        probs_diff = float(np.max(np.abs(np.array(py_info["probs"]) - np.array(cpp_info["probs"]))))
        state_l2_diff = abs(float(py_info["state_l2"]) - float(cpp_info["state_l2"]))

        return {
            "teacher_free_certified": bool(py_info["teacher_free_certified"] and cpp_info["certified"]),
            "py_runtime": py_info,
            "cpp_cli_runtime": cpp_info,
            "shared_episode_probs_max_abs_diff": probs_diff,
            "shared_episode_state_l2_diff": state_l2_diff,
            "parity_passed": bool(probs_diff < 1e-5 and state_l2_diff < 1e-4),
        }
