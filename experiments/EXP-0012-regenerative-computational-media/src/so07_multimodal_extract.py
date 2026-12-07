#!/usr/bin/env python3
"""
SO-07 Phase 1: Deterministic Asynchronous Multimodal Latent Cache Builder.

Builds ~/.cache/synaptic-continuum/SO07/multimodal_cache/ combining:
  1. Vision (512-d): Reused frozen CLIP-ViT-B/32 image ZCA latents from SO-06.
  2. Text   (384-d, UNALIGNED with CLIP): Reused frozen BAAI/bge-small-en-v1.5 ZCA latents from SO-06.
  3. CLIP-text (512-d, ALIGNED baseline): Reused frozen CLIP-ViT-B/32 text ZCA latents from SO-06.
  4. Acoustic non-speech sound (64-d x 16 temporal frames, UNALIGNED):
     Synthesizes deterministic, physically distinct environmental/industrial waveforms
     (9 roles x 30 exemplars: 18 train + 12 disjoint held-out test), extracts real
     log-mel spectral-temporal patches via torchaudio, and fits TRAIN-only ZCA whitening.

Zero private/mic/camera data. Zero network access.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

SO06_VISION_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "s3_vision_cache"
SO06_TEXT_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "s3_cache"
OUT_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO07" / "multimodal_cache"

SR = 16000
DUR_S = 0.80
N_SAMPLES = int(SR * DUR_S)  # 12800
N_MELS = 64
N_FRAMES = 16

ROLES = [
    "A1_thermal_boiler",
    "B1_structural_fracture",
    "C1_evacuate_klaxon",
    "A2_laser_arc",
    "B2_flux_hum",
    "C2_shield_shutter",
    "A3_sonar_tremor",
    "B3_reagent_bubble",
    "C3_seal_lock",
]


def l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def fit_zca(x_train: np.ndarray, eps: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    mu = x_train.mean(axis=0, keepdims=True)
    xc = x_train - mu
    cov = (xc.T @ xc) / max(1, xc.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    w = eigvecs @ np.diag(1.0 / np.sqrt(eigvals + eps)) @ eigvecs.T
    return mu.astype(np.float32), w.astype(np.float32)


def bandpass_noise(rng: np.random.Generator, n: int, f_lo: float, f_hi: float) -> np.ndarray:
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spec = np.fft.rfft(white)
    mask = ((freqs >= f_lo) & (freqs <= f_hi)).astype(np.float64)
    # smooth edges
    sig = np.fft.irfft(spec * mask, n=n)
    std = np.std(sig)
    return sig / max(std, 1e-8)


def synth_waveform(role: int, ex_idx: int, is_train: bool) -> np.ndarray:
    """
    Synthesize deterministic physical non-speech acoustic waveform for (role, ex_idx).
    Train (0..17) and Test (18..29) use disjoint parameter bands/regimes so held-out
    test exemplars are genuinely unseen acoustic realizations of the same physical class.
    """
    seed = 700001 + role * 1000 + ex_idx * 17 + (0 if is_train else 50000)
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    # Common regime shift factor: train uses [0.0, 0.55], test uses [0.65, 1.0]
    u = rng.uniform(0.0, 0.55) if is_train else rng.uniform(0.65, 1.0)
    onset = rng.uniform(0.02, 0.10) if is_train else rng.uniform(0.11, 0.18)
    env_on = 1.0 / (1.0 + np.exp(-(t - onset) * 80.0))

    if role == 0:
        # A1: Pressurized steam hiss + narrowband whistle resonance + flutter
        f_lo = 1800.0 + 700.0 * u
        f_hi = 5200.0 + 1400.0 * u
        hiss = bandpass_noise(rng, N_SAMPLES, f_lo, f_hi)
        f_whistle = 2600.0 + 600.0 * u + 120.0 * np.sin(2.0 * np.pi * (2.5 + 1.5 * u) * t)
        whistle = 0.45 * np.sin(2.0 * np.pi * f_whistle * t)
        flutter = 0.7 + 0.3 * np.sin(2.0 * np.pi * (9.0 + 5.0 * u) * t)
        sig = env_on * flutter * (0.8 * hiss + whistle)

    elif role == 1:
        # B1: Structural metallic fracture: multiple sharp impulses + inharmonic modal ring
        sig = np.zeros(N_SAMPLES, dtype=np.float64)
        n_cracks = 3 if is_train else 4
        f0 = 310.0 + 140.0 * u
        ratios = [1.0, 2.71, 4.18, 6.33]
        for k in range(n_cracks):
            tc = onset + k * (0.14 + 0.04 * u) + rng.uniform(-0.015, 0.015)
            dt = np.maximum(0.0, t - tc)
            active = (t >= tc).astype(np.float64)
            modal = sum(
                (0.7 ** m) * np.sin(2.0 * np.pi * f0 * r * dt) * np.exp(-dt * (18.0 + 8.0 * m))
                for m, r in enumerate(ratios)
            )
            crack_noise = bandpass_noise(rng, N_SAMPLES, 900.0, 4200.0) * np.exp(-dt * 45.0)
            sig += active * (modal + 0.5 * crack_noise)
        # low groan
        sig += 0.25 * env_on * np.sin(2.0 * np.pi * (95.0 + 25.0 * u) * t)

    elif role == 2:
        # C1: Two-tone emergency klaxon alarm (periodic gated FM saw/square)
        f1 = 580.0 + 120.0 * u
        f2 = 790.0 + 150.0 * u
        duty_freq = 3.2 + 0.8 * u
        gate = (np.sin(2.0 * np.pi * duty_freq * (t - onset)) > -0.1).astype(np.float64) * env_on
        tone_sel = (np.sin(2.0 * np.pi * (duty_freq * 0.5) * (t - onset)) > 0.0).astype(np.float64)
        f_inst = f1 * tone_sel + f2 * (1.0 - tone_sel)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / SR
        sig = gate * (0.7 * np.sin(phase) + 0.35 * np.sin(2.0 * phase) + 0.20 * np.sin(3.0 * phase))

    elif role == 3:
        # A2: High-voltage electric arc / laser zap (Poisson crackles + HF FM chirp bursts)
        sig = np.zeros(N_SAMPLES, dtype=np.float64)
        n_arcs = 8 if is_train else 11
        for _ in range(n_arcs):
            tc = rng.uniform(onset, DUR_S - 0.06)
            dt = np.maximum(0.0, t - tc)
            active = (t >= tc).astype(np.float64)
            f_start = 4200.0 + 1500.0 * u
            f_end = 1100.0 + 400.0 * u
            chirp_f = f_start + (f_end - f_start) * np.minimum(1.0, dt / 0.035)
            ph = 2.0 * np.pi * np.cumsum(chirp_f * active) / SR
            burst = active * np.exp(-dt * 75.0) * (np.sin(ph) + 0.6 * bandpass_noise(rng, N_SAMPLES, 2500.0, 7200.0))
            sig += burst
        sig += 0.15 * bandpass_noise(rng, N_SAMPLES, 3500.0, 7500.0) * env_on

    elif role == 4:
        # B2: Electromagnetic flux coil hum (60/120Hz + odd/even harmonics + magnetostriction beat)
        f0 = 62.0 + 18.0 * u
        beat = 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.8 + 1.2 * u) * t)
        sig = np.zeros(N_SAMPLES, dtype=np.float64)
        for h in range(1, 9):
            amp = 1.0 / (h ** 0.85)
            sig += amp * np.sin(2.0 * np.pi * (f0 * h) * t + rng.uniform(0, 2 * np.pi))
        sig = env_on * beat * sig

    elif role == 5:
        # C2: Heavy mechanical shield shutter thud + damped latch click
        t_thud = onset + 0.05
        dt1 = np.maximum(0.0, t - t_thud)
        a1 = (t >= t_thud).astype(np.float64)
        thud = a1 * np.exp(-dt1 * (22.0 + 6.0 * u)) * (
            np.sin(2.0 * np.pi * (75.0 + 20.0 * u) * dt1)
            + 0.4 * bandpass_noise(rng, N_SAMPLES, 80.0, 450.0)
        )
        t_latch = t_thud + 0.22 + 0.08 * u
        dt2 = np.maximum(0.0, t - t_latch)
        a2 = (t >= t_latch).astype(np.float64)
        click = a2 * np.exp(-dt2 * 110.0) * np.sin(2.0 * np.pi * (1450.0 + 350.0 * u) * dt2)
        sig = thud + 0.7 * click

    elif role == 6:
        # A3: Sonar ping + sub-bass seismic tremor
        t_ping = onset + 0.04
        dt = np.maximum(0.0, t - t_ping)
        ap = (t >= t_ping).astype(np.float64)
        f_ping = 1150.0 + 260.0 * u
        ping = ap * np.exp(-dt * (5.5 + 2.0 * u)) * (
            np.sin(2.0 * np.pi * f_ping * dt) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f_ping * dt)
        )
        tremor = 0.55 * env_on * bandpass_noise(rng, N_SAMPLES, 35.0, 140.0) * (
            0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t)
        )
        sig = ping + tremor

    elif role == 7:
        # B3: Chemical reagent bubbling / effervescent fizz (upward-chirp bubble pops + fizz)
        sig = 0.22 * env_on * bandpass_noise(rng, N_SAMPLES, 2200.0, 6800.0)
        n_bubbles = 14 if is_train else 18
        for _ in range(n_bubbles):
            tb = rng.uniform(onset, DUR_S - 0.05)
            dt = np.maximum(0.0, t - tb)
            ab = (t >= tb).astype(np.float64)
            f_b = 450.0 + 750.0 * rng.random() + 300.0 * u
            f_inst = f_b * (1.0 + 1.8 * np.minimum(dt / 0.03, 1.0))
            ph = 2.0 * np.pi * np.cumsum(f_inst * ab) / SR
            sig += ab * np.exp(-dt * 55.0) * np.sin(ph) * 0.65

    else:
        # C3: Pneumatic lock-down bell chime + low air release
        t_bell = onset + 0.03
        dt = np.maximum(0.0, t - t_bell)
        ab = (t >= t_bell).astype(np.float64)
        f_bell = 480.0 + 110.0 * u
        # Classic bell partials
        chime = ab * sum(
            a * np.exp(-dt * d) * np.sin(2.0 * np.pi * (f_bell * r) * dt)
            for r, a, d in [(0.5, 0.5, 3.0), (1.0, 1.0, 4.5), (1.2, 0.7, 5.5), (1.5, 0.5, 7.0), (2.0, 0.35, 9.0)]
        )
        pneum = 0.35 * ab * np.exp(-dt * 12.0) * bandpass_noise(rng, N_SAMPLES, 800.0, 2600.0)
        sig = chime + pneum

    # Add realistic low-level background sensor floor
    sig += 0.04 * rng.standard_normal(N_SAMPLES)
    peak = np.max(np.abs(sig))
    return (sig / max(peak, 1e-8)).astype(np.float32)


def eval_separation(embs: np.ndarray, labels: np.ndarray) -> dict:
    # embs: (N, D) L2-normalized
    sim = embs @ embs.T
    n = len(labels)
    within = []
    between = []
    correct = 0
    for i in range(n):
        best_j = -1
        best_s = -1e9
        for j in range(n):
            if i == j:
                continue
            s = float(sim[i, j])
            if labels[i] == labels[j]:
                within.append(s)
            else:
                between.append(s)
            if s > best_s:
                best_s = s
                best_j = j
        if best_j >= 0 and labels[best_j] == labels[i]:
            correct += 1
    w_mean = float(np.mean(within))
    b_mean = float(np.mean(between))
    return {
        "within_cos": round(w_mean, 4),
        "between_cos": round(b_mean, 4),
        "gap": round(w_mean - b_mean, 4),
        "nn_role_acc": round(correct / max(1, n), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # 1. Load frozen SO-06 Vision (CLIP image 512-d) & CLIP-text (512-d aligned baseline)
    vis_npz = np.load(SO06_VISION_DIR / "clip_vision_text_latents.npz")
    img_zca = vis_npz["img_zca"].astype(np.float32)      # (270, 512)
    clip_txt_zca = vis_npz["txt_zca"].astype(np.float32) # (270, 512)
    vis_labels = vis_npz["labels"].astype(np.int32)
    vis_is_train = vis_npz["is_train"].astype(np.uint8)

    # 2. Load frozen SO-06 Unaligned Text (bge-small 384-d)
    bge_npz = np.load(SO06_TEXT_DIR / "bge_small_latents.npz")
    bge_zca = bge_npz["zca_embs"].astype(np.float32)     # (270, 384)
    bge_labels = bge_npz["role_ids"].astype(np.int32)
    bge_is_train = bge_npz["is_train"].astype(np.uint8)

    # Verify exact alignment of (labels, is_train) ordering across both SO-06 caches
    assert img_zca.shape == (270, 512)
    assert bge_zca.shape == (270, 384)
    assert np.array_equal(vis_labels, bge_labels), "Label order mismatch between vision and bge caches"
    assert np.array_equal(vis_is_train, bge_is_train), "Train/test split mismatch between vision and bge caches"

    labels = vis_labels
    is_train = vis_is_train
    tr_mask = is_train == 1
    te_mask = is_train == 0

    # 3. Synthesize deterministic acoustic waveforms & extract 64-d x 16-frame log-mel features
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR,
        n_fft=512,
        win_length=400,
        hop_length=800,
        n_mels=N_MELS,
        f_min=40.0,
        f_max=7800.0,
        power=2.0,
    )

    waveforms = np.zeros((270, N_SAMPLES), dtype=np.float32)
    log_mels = np.zeros((270, N_FRAMES, N_MELS), dtype=np.float32)
    ex_counters = [0] * 9
    for i in range(270):
        r = int(labels[i])
        ex_idx = ex_counters[r]
        ex_counters[r] += 1
        wav = synth_waveform(r, ex_idx, bool(is_train[i]))
        waveforms[i] = wav
        with torch.no_grad():
            mel = mel_transform(torch.from_numpy(wav).unsqueeze(0))  # (1, 64, T>=16)
            lm = torch.log(mel[0, :, :N_FRAMES] + 1e-5).T.numpy()    # (16, 64)
        log_mels[i] = lm

    # Fit TRAIN-only ZCA whitening on acoustic frames (N_train * 16, 64)
    tr_frames = log_mels[tr_mask].reshape(-1, N_MELS)
    mu_aud, w_aud = fit_zca(tr_frames, eps=1e-2)
    aud_frames_zca = l2_norm(((log_mels.reshape(-1, N_MELS) - mu_aud) @ w_aud).reshape(270, N_FRAMES, N_MELS), axis=-1).astype(np.float32)
    aud_mean_zca = l2_norm(aud_frames_zca.mean(axis=1), axis=-1).astype(np.float32)

    # Save compact .npz
    npz_path = out_dir / "multimodal_cache.npz"
    np.savez_compressed(
        npz_path,
        vision_clip_zca=img_zca,
        text_bge_zca=bge_zca,
        text_clip_zca=clip_txt_zca,
        audio_frames_zca=aud_frames_zca,
        audio_mean_zca=aud_mean_zca,
        labels=labels,
        is_train=is_train,
        roles=np.array(ROLES),
    )

    # Write C++-friendly binary files:
    # 2D: [int32 N, int32 D, float32[N*D], int32[N] labels, uint8[N] is_train]
    def write_bin_2d(path: Path, arr: np.ndarray) -> None:
        with open(path, "wb") as f:
            f.write(np.array([arr.shape[0], arr.shape[1]], dtype=np.int32).tobytes())
            f.write(arr.astype(np.float32).tobytes())
            f.write(labels.tobytes())
            f.write(is_train.tobytes())

    # 3D audio frames: [int32 N, int32 T, int32 D, float32[N*T*D], int32[N] labels, uint8[N] is_train]
    def write_bin_3d(path: Path, arr: np.ndarray) -> None:
        with open(path, "wb") as f:
            f.write(np.array([arr.shape[0], arr.shape[1], arr.shape[2]], dtype=np.int32).tobytes())
            f.write(arr.astype(np.float32).tobytes())
            f.write(labels.tobytes())
            f.write(is_train.tobytes())

    vis_bin = out_dir / "vision_clip_zca.bin"
    bge_bin = out_dir / "text_bge_zca.bin"
    cliptxt_bin = out_dir / "text_clip_zca.bin"
    aud_frames_bin = out_dir / "audio_frames_zca.bin"
    aud_mean_bin = out_dir / "audio_mean_zca.bin"

    write_bin_2d(vis_bin, img_zca)
    write_bin_2d(bge_bin, bge_zca)
    write_bin_2d(cliptxt_bin, clip_txt_zca)
    write_bin_3d(aud_frames_bin, aud_frames_zca)
    write_bin_2d(aud_mean_bin, aud_mean_zca)

    def sha256_file(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    # Cross-modal sanity check: vision vs bge_text cannot even be dot-producted (512 != 384),
    # and vision vs audio_mean (512 != 64) are completely unaligned.
    manifest = {
        "campaign": "SO-07",
        "phase": "Phase 1 Multimodal Cache",
        "roles": ROLES,
        "n_total": 270,
        "n_train": int(tr_mask.sum()),
        "n_test": int(te_mask.sum()),
        "dims": {
            "vision_clip_zca": 512,
            "text_bge_zca_unaligned": 384,
            "text_clip_zca_aligned_baseline": 512,
            "audio_frames_zca": [N_FRAMES, N_MELS],
            "audio_mean_zca": N_MELS,
        },
        "acoustic_synth": {
            "sr": SR,
            "duration_s": DUR_S,
            "n_mels": N_MELS,
            "n_frames": N_FRAMES,
            "frame_hop_ms": 50.0,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "test_separation": {
            "vision_clip_zca": eval_separation(img_zca[te_mask], labels[te_mask]),
            "text_bge_zca": eval_separation(bge_zca[te_mask], labels[te_mask]),
            "text_clip_zca": eval_separation(clip_txt_zca[te_mask], labels[te_mask]),
            "audio_mean_zca": eval_separation(aud_mean_zca[te_mask], labels[te_mask]),
        },
        "files": {
            p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in [npz_path, vis_bin, bge_bin, cliptxt_bin, aud_frames_bin, aud_mean_bin]
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
