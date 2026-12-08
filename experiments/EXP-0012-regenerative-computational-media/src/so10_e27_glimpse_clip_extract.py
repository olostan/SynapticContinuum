#!/usr/bin/env python3
"""EXP-0012 SO-10 Epoch 27 (Wave 7): Active Foveal Glimpse CLIP Feature Extractor.

Builds real 64x64 RGB multi-object CIFAR-10 collages where the foreground object
(32x32) is placed at a RANDOM quadrant (TL=0, TR=1, BL=2, BR=3) over a full
64x64 background distractor image (75% BG / 25% FG), so the organism cannot
cheat by fixating a fixed coordinate.

For each collage, extracts 5 real CLIP embeddings through pinned frozen
`openai/clip-vit-base-patch32` (revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`):
  0: global_full_64x64
  1: glimpse_TL_36x36  (0, 0, 36, 36)
  2: glimpse_TR_36x36  (28, 0, 64, 36)
  3: glimpse_BL_36x36  (0, 28, 36, 64)
  4: glimpse_BR_36x36  (28, 28, 64, 64)

ZCA whitening is fitted strictly on TRAIN single images (and TRAIN text prompts).

Output binary format (portable little-endian) in --out-dir:
  - glimpse_single_zca.bin: int32 n, int32 d, float32[n, d], int32[n] label, uint8[n] is_train
  - glimpse_comp_zca.bin:   int32 n_comp, int32 n_views (5), int32 d, float32[n_comp, 5, d],
                            int32[n_comp] fg_label, int32[n_comp] bg_label, int32[n_comp] fg_quadrant
  - glimpse_text_zca.bin:   int32 n_txt, int32 d, float32[n_txt, d], int32[n_txt] label, uint8[n_txt] is_train
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.datasets import CIFAR10
from transformers import CLIPModel, CLIPProcessor

PINNED_MODEL = "openai/clip-vit-base-patch32"
PINNED_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship"
]  # 9 CIFAR-10 classes (indices 0..8)

TEXT_TEMPLATES = [
    "a photo of a {}", "a small {}", "a picture of a {}", "an image of a {}",
    "a clear view of a {}", "a close-up of a {}", "a bright photo of a {}",
    "a blurry photo of a {}", "a centered {}", "one {}",
    "a photograph of a {}", "a color photo of a {}",
    "a cropped photo of a {}", "a low resolution photo of a {}",
    "a outdoor photo of a {}", "a natural photo of a {}",
    "a sharp photo of a {}", "a scene with a {}",
    "a nice {}", "a weird {}", "a cool {}", "a fast {}",
    "a distant {}", "a tiny {}", "a wild {}", "a parked or standing {}",
    "a detailed {}", "a real {}", "an ordinary {}", "a classic {}"
]

QUADRANT_POS = [
    (0, 0),    # 0: TL
    (32, 0),   # 1: TR
    (0, 32),   # 2: BL
    (32, 32),  # 3: BR
]

GLIMPSE_BOXES = [
    (0, 0, 36, 36),    # TL 36x36
    (28, 0, 64, 36),   # TR 36x36
    (0, 28, 36, 64),   # BL 36x36
    (28, 28, 64, 64),  # BR 36x36
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_zca(x_train: np.ndarray, eps: float = 1e-3):
    mu = x_train.mean(axis=0, keepdims=True)
    xc = x_train - mu
    cov = (xc.T @ xc) / float(len(xc))
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + eps)
    W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mu.astype(np.float32), W.astype(np.float32)


def apply_zca(x: np.ndarray, mu: np.ndarray, W: np.ndarray) -> np.ndarray:
    z = (x - mu) @ W
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return (z / np.maximum(norms, 1e-12)).astype(np.float32)


@torch.no_grad()
def encode_images(model, processor, images, device, batch_size=64) -> np.ndarray:
    out = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


@torch.no_grad()
def encode_texts(model, processor, texts, device, batch_size=64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = processor(text=batch, return_tensors="pt", padding=True).to(device)
        feats = model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def compose_quadrant_collage(img_fg: Image.Image, img_bg: Image.Image, quad: int) -> Image.Image:
    """Compose a 64x64 RGB collage: full 64x64 BG distractor with 32x32 FG object at random quadrant."""
    canvas = img_bg.resize((64, 64), Image.BICUBIC).copy()
    fg_r = img_fg.resize((32, 32), Image.BICUBIC)
    canvas.paste(fg_r, QUADRANT_POS[quad])
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=12701)
    ap.add_argument("--out-dir", type=str, default=os.path.expanduser("~/.cache/synaptic-continuum/so10_e27_glimpse"))
    ap.add_argument("--cifar-root", type=str, default=os.path.expanduser("~/.cache/synaptic-continuum/cifar10"))
    ap.add_argument("--model-path", type=str, default=PINNED_MODEL)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[e27_glimpse_clip] device={device} seed={args.seed} model={args.model_path}")

    ds_train = CIFAR10(root=args.cifar_root, train=True, download=True)
    ds_test = CIFAR10(root=args.cifar_root, train=False, download=True)

    n_tr_per_cls, n_te_per_cls = 20, 12
    single_imgs = []
    single_labels = []
    single_is_train = []
    test_imgs_by_cls = {c: [] for c in range(len(CLASSES))}

    for c in range(len(CLASSES)):
        tr_idx = [i for i, (_, y) in enumerate(ds_train) if y == c]
        te_idx = [i for i, (_, y) in enumerate(ds_test) if y == c]
        chosen_tr = rng.choice(tr_idx, size=n_tr_per_cls, replace=False)
        chosen_te = rng.choice(te_idx, size=n_te_per_cls, replace=False)
        for idx in chosen_tr:
            img, _ = ds_train[int(idx)]
            single_imgs.append(img.resize((64, 64), Image.BICUBIC))
            single_labels.append(c)
            single_is_train.append(1)
        for idx in chosen_te:
            img, _ = ds_test[int(idx)]
            single_imgs.append(img.resize((64, 64), Image.BICUBIC))
            single_labels.append(c)
            single_is_train.append(0)
            test_imgs_by_cls[c].append(img)

    # Build held-out 64x64 collages with RANDOM foreground quadrant
    comp_views_flat = []  # 5 views per collage: [global, TL, TR, BL, BR]
    comp_fg = []
    comp_bg = []
    comp_quad = []
    for fg_c in range(len(CLASSES)):
        for bg_c in range(len(CLASSES)):
            if fg_c == bg_c:
                continue
            for k in range(4):
                im_f = test_imgs_by_cls[fg_c][k % n_te_per_cls]
                im_b = test_imgs_by_cls[bg_c][(k + 3) % n_te_per_cls]
                q = int(rng.integers(0, 4))
                canvas = compose_quadrant_collage(im_f, im_b, q)
                comp_views_flat.append(canvas)
                for box in GLIMPSE_BOXES:
                    comp_views_flat.append(canvas.crop(box))
                comp_fg.append(fg_c)
                comp_bg.append(bg_c)
                comp_quad.append(q)

    texts = []
    txt_labels = []
    txt_is_train = []
    for c, cname in enumerate(CLASSES):
        for ti, tmpl in enumerate(TEXT_TEMPLATES):
            texts.append(tmpl.format(cname))
            txt_labels.append(c)
            txt_is_train.append(1 if ti < 18 else 0)

    load_kwargs = {"local_files_only": args.local_files_only}
    if args.model_path == PINNED_MODEL and not args.local_files_only:
        load_kwargs["revision"] = PINNED_REV
    processor = CLIPProcessor.from_pretrained(args.model_path, **load_kwargs)
    model = CLIPModel.from_pretrained(args.model_path, **load_kwargs).to(device).eval()

    single_raw = encode_images(model, processor, single_imgs, device)
    comp_raw_flat = encode_images(model, processor, comp_views_flat, device)
    txt_raw = encode_texts(model, processor, texts, device)

    single_labels_np = np.array(single_labels, dtype=np.int32)
    single_tr_np = np.array(single_is_train, dtype=np.uint8)
    comp_fg_np = np.array(comp_fg, dtype=np.int32)
    comp_bg_np = np.array(comp_bg, dtype=np.int32)
    comp_quad_np = np.array(comp_quad, dtype=np.int32)
    txt_labels_np = np.array(txt_labels, dtype=np.int32)
    txt_tr_np = np.array(txt_is_train, dtype=np.uint8)

    # Fit ZCA strictly on TRAIN split
    mu_img, W_img = fit_zca(single_raw[single_tr_np == 1])
    single_zca = apply_zca(single_raw, mu_img, W_img)
    comp_zca_flat = apply_zca(comp_raw_flat, mu_img, W_img)
    n_comp = len(comp_fg_np)
    n_views = 5
    d = single_zca.shape[1]
    comp_zca = comp_zca_flat.reshape(n_comp, n_views, d)

    mu_txt, W_txt = fit_zca(txt_raw[txt_tr_np == 1])
    txt_zca = apply_zca(txt_raw, mu_txt, W_txt)

    # Write portable little-endian binaries
    p_single = out_dir / "glimpse_single_zca.bin"
    with open(p_single, "wb") as f:
        f.write(np.array([single_zca.shape[0], d], dtype=np.int32).tobytes())
        f.write(single_zca.tobytes())
        f.write(single_labels_np.tobytes())
        f.write(single_tr_np.tobytes())

    p_comp = out_dir / "glimpse_comp_zca.bin"
    with open(p_comp, "wb") as f:
        f.write(np.array([n_comp, n_views, d], dtype=np.int32).tobytes())
        f.write(comp_zca.tobytes())
        f.write(comp_fg_np.tobytes())
        f.write(comp_bg_np.tobytes())
        f.write(comp_quad_np.tobytes())

    p_txt = out_dir / "glimpse_text_zca.bin"
    with open(p_txt, "wb") as f:
        f.write(np.array([txt_zca.shape[0], d], dtype=np.int32).tobytes())
        f.write(txt_zca.tobytes())
        f.write(txt_labels_np.tobytes())
        f.write(txt_tr_np.tobytes())

    # Diagnostics
    tr_centroids = np.stack([
        single_zca[(single_tr_np == 1) & (single_labels_np == c)].mean(0)
        for c in range(len(CLASSES))
    ])
    tr_centroids /= np.maximum(np.linalg.norm(tr_centroids, axis=1, keepdims=True), 1e-12)

    global_fg_cos = float(np.mean([np.dot(comp_zca[i, 0], tr_centroids[comp_fg_np[i]]) for i in range(n_comp)]))
    global_bg_cos = float(np.mean([np.dot(comp_zca[i, 0], tr_centroids[comp_bg_np[i]]) for i in range(n_comp)]))
    oracle_glimpse_fg_cos = float(np.mean([
        np.dot(comp_zca[i, 1 + comp_quad_np[i]], tr_centroids[comp_fg_np[i]]) for i in range(n_comp)
    ]))
    non_fg_glimpse_fg_cos = float(np.mean([
        np.mean([np.dot(comp_zca[i, 1 + q], tr_centroids[comp_fg_np[i]]) for q in range(4) if q != comp_quad_np[i]])
        for i in range(n_comp)
    ]))

    sha_s = sha256_file(p_single)
    sha_c = sha256_file(p_comp)
    sha_t = sha256_file(p_txt)

    manifest = {
        "seed": args.seed,
        "device": device,
        "model_id": PINNED_MODEL,
        "pinned_revision": PINNED_REV,
        "n_classes": len(CLASSES),
        "classes": CLASSES,
        "n_single": int(len(single_zca)),
        "n_comp": int(n_comp),
        "n_views": int(n_views),
        "n_text": int(len(txt_zca)),
        "dim": int(d),
        "quadrant_counts": [int((comp_quad_np == q).sum()) for q in range(4)],
        "global_fg_cos": global_fg_cos,
        "global_bg_cos": global_bg_cos,
        "oracle_glimpse_fg_cos": oracle_glimpse_fg_cos,
        "non_fg_glimpse_fg_cos": non_fg_glimpse_fg_cos,
        "sha256": {
            "glimpse_single_zca.bin": sha_s,
            "glimpse_comp_zca.bin": sha_c,
            "glimpse_text_zca.bin": sha_t,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))
    print(f"PINNED_SINGLE_SHA = \"{sha_s}\"")
    print(f"PINNED_COMP_SHA   = \"{sha_c}\"")
    print(f"PINNED_TXT_SHA    = \"{sha_t}\"")


if __name__ == "__main__":
    main()
