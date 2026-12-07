#!/usr/bin/env python3
"""
SO-06 S3 Cross-Modal Vision+Text Dataset & CLIP+ZCA Extractor.

Generates 270 rich programmatic 224x224 visual scenes (9 roles x 30 scenes:
18 train + 12 strictly disjoint held-out test styles/viewpoints/entities)
with paired English captions, extracts openai/clip-vit-base-patch32 image
and text embeddings on CUDA, fits TRAIN-only ZCA whitening, and writes
compact .npz, C++-friendly .bin, and SHA-256 manifest.json.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi
from PIL import Image, ImageDraw, ImageFilter
from transformers import CLIPModel, CLIPProcessor

ROLES = [
    "A1_boiler_overheat",
    "B1_beam_fracture",
    "C1_evacuate_valve",
    "A2_laser_arc",
    "B2_flux_coil",
    "C2_shield_filter",
    "A3_sonar_tremor",
    "B3_reagent_plume",
    "C3_seal_dome",
]

TRAIN_CAPTIONS = {
    0: [
        "a pressurized red boiler tank glowing with intense thermal heat",
        "an industrial steam furnace with a rising pressure gauge needle",
        "a superheated orange reactor vessel venting hot vapor",
    ],
    1: [
        "a heavy steel girder beam showing diagonal structural fracture cracks",
        "a load-bearing metal truss bending under mechanical shear stress",
        "a riveted iron support column with a visible split seam",
    ],
    2: [
        "a bright red emergency shutoff wheel with yellow hazard stripes",
        "an evacuation valve handle beside a directional exit marker",
        "a manual safety cutoff wheel painted in high-visibility crimson",
    ],
    3: [
        "a focused cyan laser beam striking an optical glass prism",
        "a high-voltage violet electric arc discharging between electrodes",
        "a luminous coherent light ray refracting across a lens",
    ],
    4: [
        "a wound copper magnetic coil surrounded by curved flux lines",
        "a toroidal electromagnet deflecting a nearby compass needle",
        "an inductive copper solenoid generating a strong magnetic field",
    ],
    5: [
        "a dark polarized optical shield blocking intense glare",
        "a protective tinted filter visor mounted over a sensor window",
        "an opaque radiation baffle plate closing an optical aperture",
    ],
    6: [
        "concentric blue acoustic shockwaves radiating from a sonar horn",
        "a sharp seismic vibration waveform pulsing across a detector",
        "ringing ultrasonic pressure ripples emanating from a transducer",
    ],
    7: [
        "a glass laboratory flask releasing a green chemical vapor plume",
        "a bubbling amber reagent vessel emitting reactive fumes",
        "a tilted chemical beaker overflowing with glowing green mist",
    ],
    8: [
        "a bolted steel containment dome locked down with heavy clamps",
        "an airtight cylindrical bunker hatch sealed against leaks",
        "a reinforced hemispherical vault cap secured by perimeter bolts",
    ],
}

TEST_CAPTIONS = {
    0: [
        "overheated cylindrical autoclave radiating orange thermal waves",
        "crimson furnace chamber with needle pinned in the danger zone",
    ],
    1: [
        "buckled metallic crossbeam splitting along a jagged stress line",
        "sheared alloy bridge strut fracturing under heavy torque",
    ],
    2: [
        "crimson emergency handwheel mounted above diagonal warning chevrons",
        "safety isolation valve and illuminated egress arrow sign",
    ],
    3: [
        "intense turquoise photon beam splitting inside a crystal wedge",
        "crackling ultraviolet plasma spark jumping an electrode gap",
    ],
    4: [
        "helical bronze winding inducing asymmetric magnetic field arcs",
        "ring-shaped inductor coil skewing a metallic indicator needle",
    ],
    5: [
        "smoked-glass attenuation panel shielding an optical detector",
        "layered matte shutter screen attenuating bright incident light",
    ],
    6: [
        "expanding cyan acoustic wavefronts echoing from an alarm bell",
        "oscillating tremor rings spreading outward from a seismic probe",
    ],
    7: [
        "emerald aerosol cloud rising from a pressurized glass retort",
        "volatile chartreuse solution fuming inside a reaction ampoule",
    ],
    8: [
        "hermetically clamped pressure cupola with radial locking lugs",
        "armored isolation bulkhead dome bolted shut at the base",
    ],
}


def render_scene(role_idx: int, sample_idx: int, is_train: bool, rng: np.random.Generator) -> Image.Image:
    W, H = 224, 224
    # Disjoint background palettes between train and test
    if is_train:
        bg_base = rng.integers(18, 55, size=3)
        grad_dir = float(rng.uniform(0.6, 1.0))
        scale = float(rng.uniform(0.88, 1.12))
        angle = float(rng.uniform(-12.0, 12.0))
        dx = float(rng.uniform(-18, 18))
        dy = float(rng.uniform(-18, 18))
    else:
        bg_base = rng.integers(55, 115, size=3)
        grad_dir = float(rng.uniform(-0.8, -0.3))
        scale = float(rng.uniform(0.72, 1.24))
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(16.0, 28.0))
        dx = float(rng.uniform(-28, 28))
        dy = float(rng.uniform(-28, 28))

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = ((xx / W - 0.5) * grad_dir + (yy / H - 0.5) * 0.4) * 40.0
    bg = np.clip(bg_base[None, None, :] + grad[:, :, None], 0, 255).astype(np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    cx, cy = W / 2.0 + dx, H / 2.0 + dy
    r = 46.0 * scale

    if role_idx == 0:  # A1_boiler_overheat
        col = (240, 85, 25) if is_train else (255, 130, 40)
        draw.rounded_rectangle([cx - r, cy - r * 1.1, cx + r, cy + r * 1.1], radius=18, fill=col, outline=(255, 210, 120), width=4)
        # Pressure gauge
        draw.ellipse([cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45], fill=(245, 245, 235), outline=(40, 40, 40), width=3)
        draw.line([cx, cy, cx + r * 0.35, cy - r * 0.25], fill=(210, 20, 20), width=4)
        for k in range(3):
            y0 = cy - r * 1.25 - k * 10
            draw.arc([cx - r * 0.7, y0 - 10, cx + r * 0.7, y0 + 10], 190, 350, fill=(255, 190, 90), width=3)

    elif role_idx == 1:  # B1_beam_fracture
        col = (145, 155, 170) if is_train else (175, 165, 150)
        draw.rectangle([cx - r * 1.4, cy - r * 0.35, cx + r * 1.4, cy + r * 0.35], fill=col, outline=(60, 65, 75), width=4)
        draw.rectangle([cx - r * 1.4, cy - r * 0.45, cx + r * 1.4, cy - r * 0.32], fill=(95, 105, 115))
        draw.rectangle([cx - r * 1.4, cy + r * 0.32, cx + r * 1.4, cy + r * 0.45], fill=(95, 105, 115))
        # Jagged fracture crack
        pts = [(cx - 8, cy - r * 0.45), (cx + 6, cy - r * 0.1), (cx - 10, cy + r * 0.15), (cx + 8, cy + r * 0.45)]
        draw.line(pts, fill=(20, 20, 25), width=5)

    elif role_idx == 2:  # C1_evacuate_valve
        # Hazard stripe bar
        for k in range(-3, 4):
            x0 = cx + k * 24
            draw.polygon([(x0, cy + r * 0.7), (x0 + 12, cy + r * 0.7), (x0 + 24, cy + r * 1.05), (x0 + 12, cy + r * 1.05)], fill=(245, 205, 20))
        # Red shutoff wheel
        draw.ellipse([cx - r * 0.8, cy - r * 0.9, cx + r * 0.8, cy + r * 0.7], outline=(225, 30, 35), width=10)
        for a in range(0, 360, 60):
            rad = math.radians(a)
            draw.line([cx, cy - r * 0.1, cx + math.cos(rad) * r * 0.75, cy - r * 0.1 + math.sin(rad) * r * 0.75], fill=(225, 30, 35), width=6)

    elif role_idx == 3:  # A2_laser_arc
        # Prism triangle
        pts = [(cx, cy - r * 0.8), (cx - r * 0.75, cy + r * 0.6), (cx + r * 0.75, cy + r * 0.6)]
        draw.polygon(pts, fill=(110, 190, 235), outline=(220, 245, 255), width=3)
        # Laser beams
        beam_col = (0, 245, 255) if is_train else (190, 90, 255)
        draw.line([10, cy + 10, cx - r * 0.25, cy - 5], fill=beam_col, width=6)
        draw.line([cx + r * 0.25, cy - 5, W - 10, cy - 35], fill=(255, 255, 160), width=5)

    elif role_idx == 4:  # B2_flux_coil
        # Copper toroidal coil
        draw.ellipse([cx - r * 0.9, cy - r * 0.9, cx + r * 0.9, cy + r * 0.9], outline=(205, 115, 50), width=14)
        for a in range(0, 360, 30):
            rad = math.radians(a)
            x0, y0 = cx + math.cos(rad) * r * 0.7, cy + math.sin(rad) * r * 0.7
            x1, y1 = cx + math.cos(rad) * r * 1.1, cy + math.sin(rad) * r * 1.1
            draw.line([x0, y0, x1, y1], fill=(245, 175, 95), width=4)
        # Compass needle
        draw.polygon([(cx, cy - r * 0.5), (cx - 8, cy), (cx + 8, cy)], fill=(220, 40, 40))
        draw.polygon([(cx, cy + r * 0.5), (cx - 8, cy), (cx + 8, cy)], fill=(230, 230, 240))

    elif role_idx == 5:  # C2_shield_filter
        # Dark polarizing visor / baffle
        draw.rounded_rectangle([cx - r * 1.1, cy - r * 0.75, cx + r * 1.1, cy + r * 0.75], radius=14, fill=(25, 35, 50), outline=(140, 160, 190), width=5)
        for k in range(-2, 3):
            draw.line([cx - r * 0.9, cy + k * 14, cx + r * 0.9, cy + k * 14], fill=(55, 75, 105), width=3)

    elif role_idx == 6:  # A3_sonar_tremor
        # Concentric acoustic rings
        ring_col = (50, 190, 255) if is_train else (80, 235, 210)
        for k in range(1, 5):
            rk = r * 0.3 * k
            draw.ellipse([cx - rk, cy - rk, cx + rk, cy + rk], outline=ring_col, width=4)
        draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(240, 250, 255))

    elif role_idx == 7:  # B3_reagent_plume
        # Chemical flask + green vapor plume
        pts = [(cx - 14, cy - r * 0.5), (cx + 14, cy - r * 0.5), (cx + r * 0.75, cy + r * 0.8), (cx - r * 0.75, cy + r * 0.8)]
        draw.polygon(pts, fill=(130, 220, 70) if is_train else (190, 235, 50), outline=(220, 245, 220), width=3)
        for k in range(4):
            bx = cx + rng.uniform(-18, 18)
            by = cy - r * 0.7 - k * 14
            draw.ellipse([bx - 12, by - 10, bx + 12, by + 10], fill=(90, 230, 120))

    elif role_idx == 8:  # C3_seal_dome
        # Bolted containment dome
        draw.chord([cx - r * 1.05, cy - r * 0.8, cx + r * 1.05, cy + r * 1.1], 180, 360, fill=(120, 130, 140), outline=(210, 215, 225), width=4)
        draw.rectangle([cx - r * 1.15, cy + r * 0.15, cx + r * 1.15, cy + r * 0.45], fill=(80, 90, 100), outline=(190, 195, 205), width=3)
        for k in range(-3, 4):
            bx = cx + k * r * 0.32
            draw.ellipse([bx - 5, cy + r * 0.25, bx + 5, cy + r * 0.35], fill=(225, 225, 230))

    if abs(angle) > 0.1:
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=tuple(int(x) for x in bg_base))

    if not is_train:
        # Held-out test style: slight blur + sensor noise + partial occlusion bar
        img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
        arr = np.array(img, dtype=np.int16)
        arr += rng.integers(-10, 11, size=arr.shape, dtype=np.int16)
        arr[12:22, 12:76, :] = 35
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    return img


def l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def fit_zca(x_train: np.ndarray, eps: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    mu = x_train.mean(axis=0, keepdims=True)
    xc = x_train - mu
    cov = (xc.T @ xc) / max(1, xc.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + eps)
    w_zca = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mu.astype(np.float32), w_zca.astype(np.float32)


def eval_separation(embs: np.ndarray, labels: np.ndarray) -> dict:
    sim = embs @ embs.T
    n = len(labels)
    mask_off = ~np.eye(n, dtype=bool)
    same = (labels[:, None] == labels[None, :]) & mask_off
    diff = (labels[:, None] != labels[None, :]) & mask_off
    within_cos = float(sim[same].mean())
    between_cos = float(sim[diff].mean())
    # Leave-one-out 1-NN accuracy
    sim_diag = sim.copy()
    np.fill_diagonal(sim_diag, -1e9)
    nn_idx = np.argmax(sim_diag, axis=1)
    nn_acc = float((labels[nn_idx] == labels).mean())
    return {
        "within_cos": round(within_cos, 4),
        "between_cos": round(between_cos, 4),
        "gap": round(within_cos - between_cos, 4),
        "nn_role_acc": round(nn_acc, 4),
    }


def eval_cross_modal(img_embs: np.ndarray, txt_embs: np.ndarray, labels: np.ndarray) -> dict:
    sim = img_embs @ txt_embs.T
    same = labels[:, None] == labels[None, :]
    diff = labels[:, None] != labels[None, :]
    within_cos = float(sim[same].mean())
    between_cos = float(sim[diff].mean())
    nn_idx = np.argmax(sim, axis=1)
    top1_role_acc = float((labels[nn_idx] == labels).mean())
    return {
        "within_cos": round(within_cos, 4),
        "between_cos": round(between_cos, 4),
        "gap": round(within_cos - between_cos, 4),
        "img_to_txt_role_acc": round(top1_role_acc, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--seed", type=int, default=6001)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    images = []
    captions = []
    labels = []
    is_train = []

    for r_idx in range(len(ROLES)):
        for s_idx in range(30):
            tr = s_idx < 18
            images.append(render_scene(r_idx, s_idx, tr, rng))
            pool = TRAIN_CAPTIONS[r_idx] if tr else TEST_CAPTIONS[r_idx]
            captions.append(pool[s_idx % len(pool)])
            labels.append(r_idx)
            is_train.append(1 if tr else 0)

    labels_np = np.array(labels, dtype=np.int32)
    is_train_np = np.array(is_train, dtype=np.uint8)
    tr_mask = is_train_np == 1
    te_mask = is_train_np == 0

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    info = HfApi().model_info(args.model_id)
    proc = CLIPProcessor.from_pretrained(args.model_id)
    model = CLIPModel.from_pretrained(args.model_id, torch_dtype=dtype).to(device).eval()

    t0 = time.perf_counter()
    img_feats = []
    txt_feats = []
    bs = 32
    with torch.no_grad():
        for start in range(0, len(images), bs):
            batch_imgs = images[start:start + bs]
            batch_txt = captions[start:start + bs]
            inp = proc(text=batch_txt, images=batch_imgs, return_tensors="pt", padding=True).to(device)
            out = model(**inp)
            img_feats.append(out.image_embeds.float().cpu().numpy())
            txt_feats.append(out.text_embeds.float().cpu().numpy())
    if device == "cuda":
        torch.cuda.synchronize()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    elif device == "mps":
        torch.mps.synchronize()
        peak_vram_mb = torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
    else:
        peak_vram_mb = 0.0
    encode_sec = time.perf_counter() - t0

    img_raw = l2_norm(np.concatenate(img_feats, axis=0).astype(np.float32))
    txt_raw = l2_norm(np.concatenate(txt_feats, axis=0).astype(np.float32))

    # Fit TRAIN-only ZCA whitening
    mu_img, w_img = fit_zca(img_raw[tr_mask], eps=1e-2)
    mu_txt, w_txt = fit_zca(txt_raw[tr_mask], eps=1e-2)
    img_zca = l2_norm(((img_raw - mu_img) @ w_img).astype(np.float32))
    txt_zca = l2_norm(((txt_raw - mu_txt) @ w_txt).astype(np.float32))

    npz_path = out_dir / "clip_vision_text_latents.npz"
    np.savez_compressed(
        npz_path,
        img_raw=img_raw,
        txt_raw=txt_raw,
        img_zca=img_zca,
        txt_zca=txt_zca,
        labels=labels_np,
        is_train=is_train_np,
        roles=np.array(ROLES),
        captions=np.array(captions),
    )

    # C++-friendly binary files: [int32 N, int32 D, float32[N*D], int32[N] labels, uint8[N] is_train]
    def write_bin(path: Path, arr: np.ndarray) -> None:
        with open(path, "wb") as f:
            f.write(np.array([arr.shape[0], arr.shape[1]], dtype=np.int32).tobytes())
            f.write(arr.astype(np.float32).tobytes())
            f.write(labels_np.tobytes())
            f.write(is_train_np.tobytes())

    img_bin = out_dir / "clip_image_zca_latents.bin"
    txt_bin = out_dir / "clip_text_zca_latents.bin"
    write_bin(img_bin, img_zca)
    write_bin(txt_bin, txt_zca)

    def sha256_file(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    manifest = {
        "model_id": args.model_id,
        "hf_sha": info.sha,
        "dim": int(img_raw.shape[1]),
        "n_total": int(len(images)),
        "n_train": int(tr_mask.sum()),
        "n_test": int(te_mask.sum()),
        "roles": ROLES,
        "encode_sec": round(encode_sec, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "test_stats": {
            "raw_image": eval_separation(img_raw[te_mask], labels_np[te_mask]),
            "zca_image": eval_separation(img_zca[te_mask], labels_np[te_mask]),
            "raw_text": eval_separation(txt_raw[te_mask], labels_np[te_mask]),
            "zca_text": eval_separation(txt_zca[te_mask], labels_np[te_mask]),
            "raw_cross_modal_img_to_txt": eval_cross_modal(img_raw[te_mask], txt_raw[te_mask], labels_np[te_mask]),
            "zca_cross_modal_img_to_txt": eval_cross_modal(img_zca[te_mask], txt_zca[te_mask], labels_np[te_mask]),
        },
        "files": {
            npz_path.name: {"sha256": sha256_file(npz_path), "bytes": npz_path.stat().st_size},
            img_bin.name: {"sha256": sha256_file(img_bin), "bytes": img_bin.stat().st_size},
            txt_bin.name: {"sha256": sha256_file(txt_bin), "bytes": txt_bin.stat().st_size},
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
