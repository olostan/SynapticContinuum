#!/usr/bin/env python3
"""EXP-0012 SO-10 Epoch 35 (Wave 10): Public CIFAR-100 20-Superclass Pixel-Composed CLIP Extractor.

Extracts out-of-distribution visual & text embeddings from public torchvision CIFAR-100
(all 20 coarse superclasses, each containing 5 visually diverse fine-grained subclasses):
  - 480 single images (20 superclasses x 24 images: 16 train / 8 test per superclass, 64x64 RGB)
  - 480 real 64x64 RGB pixel-composed collages [Obj_A | BG_Distractor] strictly from held-out test images
  - 400 text prompt embeddings (20 superclasses x 20 templates: 12 train / 8 test per superclass)
Encoded with pinned frozen `openai/clip-vit-base-patch32`
(revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), ZCA-whitened strictly on TRAIN split!
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.datasets import CIFAR100
from transformers import CLIPModel, CLIPProcessor

PINNED_MODEL = "openai/clip-vit-base-patch32"
PINNED_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

SUPERCLASSES = [
    "aquatic_mammals",
    "fish",
    "flowers",
    "food_containers",
    "fruit_and_vegetables",
    "household_electrical_devices",
    "household_furniture",
    "insects",
    "large_carnivores",
    "large_man-made_outdoor_things",
    "large_natural_outdoor_scenes",
    "large_omnivores_and_herbivores",
    "medium_mammals",
    "non-insect_invertebrates",
    "people",
    "reptiles",
    "small_mammals",
    "trees",
    "vehicles_1",
    "vehicles_2",
]

SUPERCLASS_PROMPTS = {
    "aquatic_mammals": "aquatic mammal",
    "fish": "fish",
    "flowers": "flower",
    "food_containers": "food container",
    "fruit_and_vegetables": "fruit or vegetable",
    "household_electrical_devices": "household electrical device",
    "household_furniture": "household furniture",
    "insects": "insect",
    "large_carnivores": "large carnivore",
    "large_man-made_outdoor_things": "large man-made outdoor structure",
    "large_natural_outdoor_scenes": "large natural outdoor scene",
    "large_omnivores_and_herbivores": "large herbivore or omnivore",
    "medium_mammals": "medium mammal",
    "non-insect_invertebrates": "invertebrate",
    "people": "person",
    "reptiles": "reptile",
    "small_mammals": "small mammal",
    "trees": "tree",
    "vehicles_1": "land or rail vehicle",
    "vehicles_2": "heavy or utility vehicle",
}

TEXT_TEMPLATES = [
    "a photo of a {}",
    "a small {}",
    "a picture of a {}",
    "an image of a {}",
    "a clear view of a {}",
    "a close-up of a {}",
    "a bright photo of a {}",
    "a blurry photo of a {}",
    "a centered {}",
    "one {}",
    "a photograph of a {}",
    "a color photo of a {}",
    # Test templates (indices 12..19)
    "a cropped photo of a {}",
    "a low resolution photo of a {}",
    "an outdoor photo of a {}",
    "a natural photo of a {}",
    "a sharp photo of a {}",
    "a scene with a {}",
    "a detailed {}",
    "a real {}",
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
        batch = images[i : i + batch_size]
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
        batch = texts[i : i + batch_size]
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


def load_coarse_labels(cifar_root: Path, split: str):
    pkl_path = cifar_root / "cifar-100-python" / split
    with open(pkl_path, "rb") as f:
        entry = pickle.load(f, encoding="latin1")
    return entry["coarse_labels"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=13501)
    ap.add_argument("--out-dir", type=str, default=os.path.expanduser("~/.cache/synaptic-continuum/so10_e35_cifar100"))
    ap.add_argument("--cifar-root", type=str, default=os.path.expanduser("~/.cache/synaptic-continuum/cifar100"))
    ap.add_argument("--model-path", type=str, default=PINNED_MODEL)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cifar_root = Path(args.cifar_root)
    cifar_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[e35_cifar100_clip] device={device} seed={args.seed} model={args.model_path}")

    ds_train = CIFAR100(root=str(cifar_root), train=True, download=True)
    ds_test = CIFAR100(root=str(cifar_root), train=False, download=True)

    with open(cifar_root / "cifar-100-python" / "meta", "rb") as f:
        meta = pickle.load(f, encoding="latin1")
    assert meta["coarse_label_names"] == SUPERCLASSES, f"Unexpected coarse_label_names: {meta['coarse_label_names']}"

    tr_coarse = load_coarse_labels(cifar_root, "train")
    te_coarse = load_coarse_labels(cifar_root, "test")

    # 20 superclasses x 24 real images = 480 single images (16 train + 8 test per superclass)
    n_tr_per_cls, n_te_per_cls = 16, 8
    single_imgs = []
    single_labels = []
    single_is_train = []
    test_imgs_by_cls = {c: [] for c in range(len(SUPERCLASSES))}

    for c in range(len(SUPERCLASSES)):
        tr_idx = [i for i, y in enumerate(tr_coarse) if y == c]
        te_idx = [i for i, y in enumerate(te_coarse) if y == c]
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

    # 480 real 64x64 RGB pixel-composed collages [Obj_A | BG_Distractor] strictly from held-out test images
    # 20 fg superclasses x 24 collages = 480
    comp_imgs = []
    comp_fg = []
    comp_bg = []
    n_cls = len(SUPERCLASSES)
    for fg_c in range(n_cls):
        for k in range(24):
            bg_c = (fg_c + 1 + (k % (n_cls - 1))) % n_cls
            im_f = test_imgs_by_cls[fg_c][k % n_te_per_cls]
            im_b = test_imgs_by_cls[bg_c][(k + 3) % n_te_per_cls]
            comp_imgs.append(compose_collage(im_f, im_b))
            comp_fg.append(fg_c)
            comp_bg.append(bg_c)

    # 400 text prompt embeddings (20 superclasses x 20 templates: 12 train, 8 test)
    texts = []
    txt_labels = []
    txt_is_train = []
    for c, cname in enumerate(SUPERCLASSES):
        prompt_name = SUPERCLASS_PROMPTS[cname]
        for ti, tmpl in enumerate(TEXT_TEMPLATES):
            texts.append(tmpl.format(prompt_name))
            txt_labels.append(c)
            txt_is_train.append(1 if ti < 12 else 0)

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

    tr_centroids = np.stack([single_zca[(single_tr_np == 1) & (single_labels_np == c)].mean(0) for c in range(n_cls)])
    tr_centroids /= np.maximum(np.linalg.norm(tr_centroids, axis=1, keepdims=True), 1e-12)
    fg_cos = float(np.mean([np.dot(comp_zca[i], tr_centroids[comp_fg_np[i]]) for i in range(len(comp_zca))]))
    bg_cos = float(np.mean([np.dot(comp_zca[i], tr_centroids[comp_bg_np[i]]) for i in range(len(comp_zca))]))

    manifest = {
        "seed": args.seed,
        "device": device,
        "model_id": PINNED_MODEL,
        "pinned_revision": PINNED_REV,
        "n_classes": n_cls,
        "classes": SUPERCLASSES,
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
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
