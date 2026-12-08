#!/usr/bin/env python3
"""EXP-0012 SO-10 Epoch 4: Real Pixel-Composed Multi-Object CIFAR-10 CLIP Feature Extractor.

Addresses PI #7524079613 Critique #2 directly:
  Instead of summing two cached CLIP embeddings (0.707*x1 + 0.707*xbg), this script
  composes REAL 64x64 RGB pixel collages from public CIFAR-10 train/test images:
    - Single objects (64x64 resized CIFAR-10 images, 9 classes, 20 train / 12 test per class)
    - Real pixel-composed multi-object scenes (64x64 left/right RGB collage: [Obj_A | BG_Distractor]
      strictly from held-out test images!)
    - Text prompts for the 9 classes (for equal delayed-naming evaluation across all substrates & baselines)
  and encodes ALL pixel images through pinned frozen `openai/clip-vit-base-patch32`
  (revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), ZCA-whitened strictly on the TRAIN split!

Output binary format (portable little-endian):
  - single_img_zca.bin: int32 n, int32 d, float32[n, d], int32[n] label, uint8[n] is_train
  - comp_img_zca.bin:   int32 n_comp, int32 d, float32[n_comp, d], int32[n_comp] fg_label, int32[n_comp] bg_label
  - text_zca.bin:       int32 n_txt, int32 d, float32[n_txt, d], int32[n_txt] label, uint8[n_txt] is_train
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
] # 9 CIFAR-10 classes (indices 0..8)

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


def compose_collage(img_fg: Image.Image, img_bg: Image.Image) -> Image.Image:
    """Compose a real 64x64 RGB pixel scene: left half = fg object, right half = bg distractor."""
    canvas = Image.new("RGB", (64, 64))
    fg_r = img_fg.resize((32, 64), Image.BICUBIC)
    bg_r = img_bg.resize((32, 64), Image.BICUBIC)
    canvas.paste(fg_r, (0, 0))
    canvas.paste(bg_r, (32, 0))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=10401)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--cifar-root", type=str, default=os.path.expanduser("~/.cache/synaptic-continuum/cifar10"))
    ap.add_argument("--model-path", type=str, default=PINNED_MODEL)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[pixel_clip] device={device} seed={args.seed} model={args.model_path}")

    ds_train = CIFAR10(root=args.cifar_root, train=True, download=True)
    ds_test = CIFAR10(root=args.cifar_root, train=False, download=True)

    # Sample 20 train and 12 test images per class (9 classes)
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
            img64 = img.resize((64, 64), Image.BICUBIC)
            single_imgs.append(img64)
            single_labels.append(c)
            single_is_train.append(0)
            test_imgs_by_cls[c].append(img)

    # Build REAL pixel-composed multi-object test collages: for every (fg_cls, bg_cls != fg_cls), 6 held-out collages!
    comp_imgs = []
    comp_fg = []
    comp_bg = []
    for fg_c in range(len(CLASSES)):
        for bg_c in range(len(CLASSES)):
            if fg_c == bg_c:
                continue
            for k in range(4):
                im_f = test_imgs_by_cls[fg_c][k % n_te_per_cls]
                im_b = test_imgs_by_cls[bg_c][(k + 3) % n_te_per_cls]
                comp_imgs.append(compose_collage(im_f, im_b))
                comp_fg.append(fg_c)
                comp_bg.append(bg_c)

    # Text prompts (18 train templates, 12 test templates per class)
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
    comp_raw = encode_images(model, processor, comp_imgs, device)
    txt_raw = encode_texts(model, processor, texts, device)

    single_labels_np = np.array(single_labels, dtype=np.int32)
    single_tr_np = np.array(single_is_train, dtype=np.uint8)
    comp_fg_np = np.array(comp_fg, dtype=np.int32)
    comp_bg_np = np.array(comp_bg, dtype=np.int32)
    txt_labels_np = np.array(txt_labels, dtype=np.int32)
    txt_tr_np = np.array(txt_is_train, dtype=np.uint8)

    # Fit ZCA strictly on TRAIN split!
    mu_img, W_img = fit_zca(single_raw[single_tr_np == 1])
    single_zca = apply_zca(single_raw, mu_img, W_img)
    comp_zca = apply_zca(comp_raw, mu_img, W_img)

    mu_txt, W_txt = fit_zca(txt_raw[txt_tr_np == 1])
    txt_zca = apply_zca(txt_raw, mu_txt, W_txt)

    # Save portable binaries
    p_single = out_dir / "pixel_single_zca.bin"
    with open(p_single, "wb") as f:
        f.write(np.array([single_zca.shape[0], single_zca.shape[1]], dtype=np.int32).tobytes())
        f.write(single_zca.tobytes())
        f.write(single_labels_np.tobytes())
        f.write(single_tr_np.tobytes())

    p_comp = out_dir / "pixel_comp_zca.bin"
    with open(p_comp, "wb") as f:
        f.write(np.array([comp_zca.shape[0], comp_zca.shape[1]], dtype=np.int32).tobytes())
        f.write(comp_zca.tobytes())
        f.write(comp_fg_np.tobytes())
        f.write(comp_bg_np.tobytes())

    p_txt = out_dir / "pixel_text_zca.bin"
    with open(p_txt, "wb") as f:
        f.write(np.array([txt_zca.shape[0], txt_zca.shape[1]], dtype=np.int32).tobytes())
        f.write(txt_zca.tobytes())
        f.write(txt_labels_np.tobytes())
        f.write(txt_tr_np.tobytes())

    # Diagnostic: cosine between real pixel collage and foreground vs background single centroids
    tr_centroids = np.stack([single_zca[(single_tr_np == 1) & (single_labels_np == c)].mean(0) for c in range(len(CLASSES))])
    tr_centroids /= np.maximum(np.linalg.norm(tr_centroids, axis=1, keepdims=True), 1e-12)
    fg_cos = float(np.mean([np.dot(comp_zca[i], tr_centroids[comp_fg_np[i]]) for i in range(len(comp_zca))]))
    bg_cos = float(np.mean([np.dot(comp_zca[i], tr_centroids[comp_bg_np[i]]) for i in range(len(comp_zca))]))

    manifest = {
        "seed": args.seed,
        "device": device,
        "model_id": PINNED_MODEL,
        "pinned_revision": PINNED_REV,
        "n_classes": len(CLASSES),
        "classes": CLASSES,
        "n_single": int(len(single_zca)),
        "n_comp_pixel_collages": int(len(comp_zca)),
        "n_text": int(len(txt_zca)),
        "dim": int(single_zca.shape[1]),
        "comp_fg_centroid_cos": round(fg_cos, 4),
        "comp_bg_centroid_cos": round(bg_cos, 4),
        "elapsed_sec": round(time.time() - t0, 2),
        "files": {
            "pixel_single_zca.bin": {"bytes": p_single.stat().st_size, "sha256": sha256_file(p_single)},
            "pixel_comp_zca.bin": {"bytes": p_comp.stat().st_size, "sha256": sha256_file(p_comp)},
            "pixel_text_zca.bin": {"bytes": p_txt.stat().st_size, "sha256": sha256_file(p_txt)},
        }
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
