#!/usr/bin/env python3
"""
SO-19 Stage 4: Real Cached Vision-Organ Activation Stream Extractor.

Zero cold downloads: loads cached CIFAR-100 natural photographs and a frozen
self-supervised pretrained vision organ (DINOv2-ViT-S/14) strictly from local
caches, extracts L2-normalized 384-d activations, fits an UNSUPERVISED PCA
projection (384 -> D_OBS=24) ONLY on a disjoint calibration subset of unrelated
classes (zero label leakage, zero image overlap), and writes a compact binary
feature pack to /tmp/so19_real_vision_organ_pack.bin plus provenance manifest.
"""

import argparse
import hashlib
import json
import os
import pickle
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


SELECTED_CLASSES = [
    "dolphin",       # 0: aquatic_mammals
    "aquarium_fish", # 1: fish
    "rose",          # 2: flowers
    "bottle",        # 3: food_containers
    "apple",         # 4: fruit_and_vegetables
    "clock",         # 5: household_electrical_devices
    "chair",         # 6: household_furniture
    "butterfly",     # 7: insects
    "lion",          # 8: large_carnivores
    "bridge",        # 9: large_man-made_outdoor_things
    "mountain",      # 10: large_natural_outdoor_scenes
    "elephant",      # 11: large_omnivores_and_herbivores
    "turtle",        # 12: reptiles
    "oak_tree",      # 13: trees
    "bicycle",       # 14: vehicles_1
    "tractor",       # 15: vehicles_2
]

N_TRAIN_PER_CLASS = 20
N_TEST_PER_CLASS = 10
N_CALIB_PER_OTHER_CLASS = 20
D_OBS = 24


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_cifar100_dir() -> str:
    candidates = [
        os.path.expanduser("~/.cache/synaptic-continuum/cifar100/cifar-100-python"),
        "/tmp/sc15_data/cifar-100-python",
    ]
    for p in candidates:
        if os.path.isfile(os.path.join(p, "train")) and os.path.isfile(os.path.join(p, "test")):
            return p
    raise FileNotFoundError("Cached CIFAR-100 dataset not found in local cache paths.")


def load_dinov2_offline(device: torch.device) -> torch.nn.Module:
    hub_dir = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
    ckpt_path = os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
    if not os.path.isdir(hub_dir) or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Offline DINOv2 cache missing: hub_dir={hub_dir}, ckpt_path={ckpt_path}"
        )
    model = torch.hub.load(hub_dir, "dinov2_vits14", source="local", pretrained=False, verbose=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def extract_features(model: torch.nn.Module, imgs_uint8: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    tf = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    outs = []
    with torch.no_grad():
        for i in range(0, len(imgs_uint8), batch_size):
            batch = torch.stack([tf(Image.fromarray(im)) for im in imgs_uint8[i : i + batch_size]]).to(device)
            feat = model(batch).float().cpu().numpy()
            outs.append(feat)
    feats = np.concatenate(outs, axis=0).astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-8)
    return feats


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-8)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-bin", default="/tmp/so19_real_vision_organ_pack.bin")
    parser.add_argument(
        "--out-manifest",
        default="/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/configs/so19_real_organ_manifest.json",
    )
    parser.add_argument("--whiten", action="store_true", help="Optionally whiten PCs by 1/sqrt(eigval) before L2 norm")
    args = parser.parse_args()

    t0 = time.time()
    cifar_dir = find_cifar100_dir()
    with open(os.path.join(cifar_dir, "meta"), "rb") as f:
        meta = pickle.load(f, encoding="latin1")
    with open(os.path.join(cifar_dir, "train"), "rb") as f:
        tr = pickle.load(f, encoding="bytes")
    with open(os.path.join(cifar_dir, "test"), "rb") as f:
        te = pickle.load(f, encoding="bytes")

    fine_names = meta["fine_label_names"]
    coarse_names = meta["coarse_label_names"]
    name_to_id = {name: i for i, name in enumerate(fine_names)}
    sel_ids = [name_to_id[name] for name in SELECTED_CLASSES]
    sel_id_set = set(sel_ids)

    tr_imgs = tr[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    tr_fine = np.array(tr[b"fine_labels"], dtype=np.int64)
    tr_coarse = np.array(tr[b"coarse_labels"], dtype=np.int64)
    te_imgs = te[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    te_fine = np.array(te[b"fine_labels"], dtype=np.int64)

    # Verify all 16 selected classes come from 16 distinct coarse superclasses
    sel_coarse_ids = []
    for fid in sel_ids:
        idx = int(np.where(tr_fine == fid)[0][0])
        sel_coarse_ids.append(int(tr_coarse[idx]))
    assert len(set(sel_coarse_ids)) == len(SELECTED_CLASSES), "Selected classes must span distinct coarse superclasses"

    # 1. Build disjoint calibration images from the OTHER 84 classes (zero overlap, zero labels used in PCA)
    calib_imgs = []
    for fid in range(100):
        if fid in sel_id_set:
            continue
        idxs = np.where(tr_fine == fid)[0][:N_CALIB_PER_OTHER_CLASS]
        calib_imgs.append(tr_imgs[idxs])
    calib_imgs = np.concatenate(calib_imgs, axis=0)

    # 2. Build 16 classes x (20 train + 10 test) = 480 real stream images
    stream_imgs = []
    stream_train_orig_indices = []
    stream_test_orig_indices = []
    for fid in sel_ids:
        tr_idx = np.where(tr_fine == fid)[0][:N_TRAIN_PER_CLASS]
        te_idx = np.where(te_fine == fid)[0][:N_TEST_PER_CLASS]
        assert len(tr_idx) == N_TRAIN_PER_CLASS and len(te_idx) == N_TEST_PER_CLASS
        stream_train_orig_indices.append(tr_idx.tolist())
        stream_test_orig_indices.append(te_idx.tolist())
        stream_imgs.append(tr_imgs[tr_idx])
        stream_imgs.append(te_imgs[te_idx])
    stream_imgs = np.concatenate(stream_imgs, axis=0)
    assert len(stream_imgs) == len(SELECTED_CLASSES) * (N_TRAIN_PER_CLASS + N_TEST_PER_CLASS)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_dinov2_offline(device)

    calib_raw = extract_features(model, calib_imgs, device)
    stream_raw = extract_features(model, stream_imgs, device)
    d_raw = stream_raw.shape[1]

    # 3. Unsupervised PCA fit strictly on disjoint calibration set
    pca_mean = calib_raw.mean(axis=0, keepdims=True)
    calib_centered = calib_raw - pca_mean
    # SVD on (N_calib, d_raw)
    _, S, Vt = np.linalg.svd(calib_centered, full_matrices=False)
    eigvals = (S ** 2) / max(1, len(calib_centered) - 1)
    total_var = float(eigvals.sum())
    explained_ratio = float(eigvals[:D_OBS].sum() / max(total_var, 1e-12))

    components = Vt[:D_OBS].astype(np.float32)  # (D_OBS, d_raw)
    if args.whiten:
        scale = 1.0 / np.sqrt(np.maximum(eigvals[:D_OBS], 1e-6))
        components_proj = components * scale[:, None].astype(np.float32)
    else:
        components_proj = components

    stream_centered = stream_raw - pca_mean
    stream_pca = stream_centered @ components_proj.T
    stream_pca = l2_normalize_rows(stream_pca)

    # Compute diagnostic statistics (for manifest transparency)
    n_per_cls = N_TRAIN_PER_CLASS + N_TEST_PER_CLASS
    pca_by_cls = stream_pca.reshape(len(SELECTED_CLASSES), n_per_cls, D_OBS)
    raw_by_cls = stream_raw.reshape(len(SELECTED_CLASSES), n_per_cls, d_raw)

    # Train-only & train-vs-test intra-class vs inter-class cosine
    intra_cos_train = []
    intra_cos_test_to_train = []
    inter_cos_train = []
    centroids_train = l2_normalize_rows(pca_by_cls[:, :N_TRAIN_PER_CLASS, :].mean(axis=1))
    nn_correct_pca = 0
    nn_correct_raw = 0
    total_test = len(SELECTED_CLASSES) * N_TEST_PER_CLASS

    tr_flat_pca = pca_by_cls[:, :N_TRAIN_PER_CLASS, :].reshape(-1, D_OBS)
    tr_flat_raw = raw_by_cls[:, :N_TRAIN_PER_CLASS, :].reshape(-1, d_raw)
    tr_labels = np.repeat(np.arange(len(SELECTED_CLASSES)), N_TRAIN_PER_CLASS)

    for c in range(len(SELECTED_CLASSES)):
        feats_tr = pca_by_cls[c, :N_TRAIN_PER_CLASS, :]
        sim_mat = feats_tr @ feats_tr.T
        triu = sim_mat[np.triu_indices(N_TRAIN_PER_CLASS, k=1)]
        intra_cos_train.append(float(triu.mean()))

        feats_te = pca_by_cls[c, N_TRAIN_PER_CLASS:, :]
        sim_tt = feats_te @ feats_tr.T
        intra_cos_test_to_train.append(float(sim_tt.mean()))

        # 1-NN accuracy on unseen test photos
        preds_pca = tr_labels[np.argmax(feats_te @ tr_flat_pca.T, axis=1)]
        nn_correct_pca += int((preds_pca == c).sum())

        raw_te = raw_by_cls[c, N_TRAIN_PER_CLASS:, :]
        preds_raw = tr_labels[np.argmax(raw_te @ tr_flat_raw.T, axis=1)]
        nn_correct_raw += int((preds_raw == c).sum())

    for c1 in range(len(SELECTED_CLASSES)):
        for c2 in range(c1 + 1, len(SELECTED_CLASSES)):
            sim_12 = pca_by_cls[c1, :N_TRAIN_PER_CLASS, :] @ pca_by_cls[c2, :N_TRAIN_PER_CLASS, :].T
            inter_cos_train.append(float(sim_12.mean()))

    # 4. Write compact binary pack
    os.makedirs(os.path.dirname(args.out_bin), exist_ok=True)
    with open(args.out_bin, "wb") as f:
        f.write(b"SO19RVP1")
        f.write(
            struct.pack(
                "<6IfI",
                1,
                len(SELECTED_CLASSES),
                N_TRAIN_PER_CLASS,
                N_TEST_PER_CLASS,
                D_OBS,
                d_raw,
                explained_ratio,
                0,
            )
        )
        f.write(stream_pca.astype(np.float32).tobytes())
        f.write(stream_raw.astype(np.float32).tobytes())
        f.write(pca_mean.reshape(-1).astype(np.float32).tobytes())
        f.write(components_proj.astype(np.float32).tobytes())

    bin_sha = sha256_file(args.out_bin)
    bin_bytes = os.path.getsize(args.out_bin)

    manifest = {
        "schema": "so19_real_vision_organ_manifest_v1",
        "dataset": {
            "name": "CIFAR-100",
            "local_cache_dir": cifar_dir,
            "train_sha256": sha256_file(os.path.join(cifar_dir, "train")),
            "test_sha256": sha256_file(os.path.join(cifar_dir, "test")),
            "selected_classes": [
                {
                    "slot": i,
                    "fine_id": int(sel_ids[i]),
                    "fine_name": SELECTED_CLASSES[i],
                    "coarse_id": int(sel_coarse_ids[i]),
                    "coarse_name": coarse_names[sel_coarse_ids[i]],
                    "n_train": N_TRAIN_PER_CLASS,
                    "n_test": N_TEST_PER_CLASS,
                }
                for i in range(len(SELECTED_CLASSES))
            ],
            "total_stream_images": int(len(stream_imgs)),
            "pca_calibration_images": int(len(calib_imgs)),
            "pca_calibration_classes": 84,
            "pca_overlap_with_stream_classes": 0,
            "pca_overlap_with_stream_images": 0,
        },
        "vision_organ": {
            "name": "DINOv2-ViT-S/14",
            "source": "local_torch_hub_cache",
            "checkpoint": "dinov2_vits14_pretrain.pth",
            "checkpoint_sha256": sha256_file(
                os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
            ),
            "raw_dim": int(d_raw),
            "ssl_only_no_classification_head": True,
            "device": str(device),
        },
        "projection": {
            "method": "unsupervised_pca_disjoint_classes" + ("_whitened" if args.whiten else ""),
            "d_obs": D_OBS,
            "explained_variance_ratio_top24": explained_ratio,
            "l2_normalized": True,
        },
        "diagnostics": {
            "mean_intra_class_train_cos_pca24": float(np.mean(intra_cos_train)),
            "mean_intra_class_test_to_train_cos_pca24": float(np.mean(intra_cos_test_to_train)),
            "mean_inter_class_train_cos_pca24": float(np.mean(inter_cos_train)),
            "1nn_unseen_test_acc_pca24": float(nn_correct_pca / total_test),
            "1nn_unseen_test_acc_raw384": float(nn_correct_raw / total_test),
            "extraction_wall_sec": round(time.time() - t0, 3),
        },
        "binary_pack": {
            "path": args.out_bin,
            "bytes": int(bin_bytes),
            "sha256": bin_sha,
            "format": "SO19RVP1_little_endian_float32",
        },
    }

    os.makedirs(os.path.dirname(args.out_manifest), exist_ok=True)
    with open(args.out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[SO19-Stage4] Extracted {len(stream_imgs)} stream + {len(calib_imgs)} calib images in {manifest['diagnostics']['extraction_wall_sec']}s")
    print(f"[SO19-Stage4] Binary pack: {args.out_bin} ({bin_bytes} bytes, sha256={bin_sha[:16]}...)")
    print(f"[SO19-Stage4] PCA-24 explained var: {explained_ratio:.4f}")
    print(f"[SO19-Stage4] Intra-class train cos: {manifest['diagnostics']['mean_intra_class_train_cos_pca24']:.4f}, "
          f"test-to-train cos: {manifest['diagnostics']['mean_intra_class_test_to_train_cos_pca24']:.4f}, "
          f"inter-class cos: {manifest['diagnostics']['mean_inter_class_train_cos_pca24']:.4f}")
    print(f"[SO19-Stage4] 1-NN unseen test acc: PCA-24={manifest['diagnostics']['1nn_unseen_test_acc_pca24']:.4f}, "
          f"Raw-384={manifest['diagnostics']['1nn_unseen_test_acc_raw384']:.4f}")


if __name__ == "__main__":
    main()
