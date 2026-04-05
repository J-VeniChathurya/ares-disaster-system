"""
src/dataset.py
--------------
Loads xBD tier1 + tier3 data.

Your dataset layout (pre and post MIXED in the same folder):
    data/tier1/images/hurricane_00_pre_disaster.png
    data/tier1/images/hurricane_00_post_disaster.png
    data/tier1/labels/hurricane_00_post_disaster.json
    data/tier3/ ... same structure

This file handles all of that automatically.
"""

import os
import json
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


# ── Damage class → integer ────────────────────────────────────────────────────
DAMAGE_MAP = {
    "no-damage":     0,
    "minor-damage":  1,
    "major-damage":  2,
    "destroyed":     3,
    "un-classified": 0,
}


# ── Find all scene pairs ──────────────────────────────────────────────────────

def find_scene_pairs(tier_dirs):
    """
    Scan tier directories and return a list of (pre_path, post_path, label_path) tuples.
    pre and post images live in the SAME images/ folder — we match them by name.
    
    Args:
        tier_dirs: list of strings, e.g. ["data/tier1", "data/tier3"]
    
    Returns:
        List of dicts: {pre, post, label}
    """
    pairs = []
    for tier_dir in tier_dirs:
        img_dir   = Path(tier_dir) / "images"
        label_dir = Path(tier_dir) / "labels"

        if not img_dir.exists():
            print(f"[dataset] Warning: {img_dir} not found, skipping.")
            continue

        # Find all pre-disaster images
        pre_images = sorted(img_dir.glob("*_pre_disaster.png"))
        if not pre_images:
            pre_images = sorted(img_dir.glob("*_pre_disaster.jpg"))

        for pre_path in pre_images:
            # Build the matching post path (same folder, replace _pre_ with _post_)
            post_name = pre_path.name.replace("_pre_disaster", "_post_disaster")
            post_path = img_dir / post_name

            if not post_path.exists():
                continue   # skip if post image is missing

            # Find the label JSON (post-disaster labels have damage info)
            label_name = post_name.replace(".png", ".json").replace(".jpg", ".json")
            label_path = label_dir / label_name

            pairs.append({
                "pre":   str(pre_path),
                "post":  str(post_path),
                "label": str(label_path) if label_path.exists() else None,
            })

    print(f"[dataset] Found {len(pairs)} scene pairs across {len(tier_dirs)} tier(s)")
    return pairs


def split_pairs(pairs, train_ratio=0.80, val_ratio=0.10, seed=42):
    """Split scene pairs into train / val / test."""
    random.seed(seed)
    data = pairs.copy()
    random.shuffle(data)
    n        = len(data)
    n_train  = int(n * train_ratio)
    n_val    = int(n * val_ratio)
    return (
        data[:n_train],
        data[n_train: n_train + n_val],
        data[n_train + n_val:],
    )


# ── Mask builder ──────────────────────────────────────────────────────────────

def build_damage_mask(label_path, height, width):
    """
    Parse xBD JSON label → uint8 damage mask [H, W] with values 0-3.
    Returns zeros if label_path is None or file doesn't exist.
    """
    mask = np.zeros((height, width), dtype=np.uint8)

    if label_path is None or not Path(label_path).exists():
        return mask

    try:
        with open(label_path) as f:
            data = json.load(f)
    except Exception:
        return mask

    for feat in data.get("features", {}).get("xy", []):
        props   = feat.get("properties", {})
        subtype = props.get("subtype", "no-damage").lower().strip()
        cls_id  = DAMAGE_MAP.get(subtype, 0)

        geom   = feat.get("geometry", {})
        coords = geom.get("coordinates", [])
        gtype  = geom.get("type", "")

        if gtype == "Polygon" and coords:
            try:
                pts = np.array(coords[0], dtype=np.int32)
                if len(pts) >= 3:
                    cv2.fillPoly(mask, [pts], int(cls_id))
            except Exception:
                pass
        elif gtype == "MultiPolygon" and coords:
            for ring in coords:
                try:
                    pts = np.array(ring[0], dtype=np.int32)
                    if len(pts) >= 3:
                        cv2.fillPoly(mask, [pts], int(cls_id))
                except Exception:
                    pass

    return mask


def build_flood_mask_ndwi(post_image, threshold=None):
    """
    NDWI-based flood mask from post-disaster RGB image.
    NDWI ≈ (Green - Red) / (Green + Red)  for RGB-only imagery.
    Returns binary uint8 mask.
    """
    if threshold is None:
        threshold = cfg.NDWI_THRESHOLD
    g    = post_image[:, :, 1].astype(np.float32)
    r    = post_image[:, :, 0].astype(np.float32)
    ndwi = (g - r) / (g + r + 1e-8)
    mask = (ndwi > threshold).astype(np.uint8)
    # Clean small noise blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# ── Augmentation ──────────────────────────────────────────────────────────────

def get_transforms(is_train=True):
    """
    Returns an Albumentations pipeline.
    additional_targets ensures pre and post images get IDENTICAL spatial transforms.
    """
    extra = {"image2": "image", "mask2": "mask"}   # mask2 = flood mask

    if is_train:
        return A.Compose([
            A.RandomResizedCrop(cfg.CHIP_SIZE, cfg.CHIP_SIZE, scale=(0.75, 1.0), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, p=0.4),
            A.GaussNoise(var_limit=(10, 40), p=0.2),
            A.RandomFog(fog_coef_lower=0.05, fog_coef_upper=0.2, p=0.1),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ], additional_targets=extra)
    else:
        return A.Compose([
            A.Resize(cfg.CHIP_SIZE, cfg.CHIP_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ], additional_targets=extra)


# ── Dataset class ─────────────────────────────────────────────────────────────

class XBDDataset(Dataset):
    """
    PyTorch Dataset for xBD bi-temporal disaster imagery.

    Usage:
        pairs = find_scene_pairs(["data/tier1", "data/tier3"])
        train_pairs, val_pairs, test_pairs = split_pairs(pairs)
        train_ds = XBDDataset(train_pairs, is_train=True)
        val_ds   = XBDDataset(val_pairs,   is_train=False)
    """

    def __init__(self, pairs, is_train=True):
        self.pairs     = pairs
        self.transform = get_transforms(is_train)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]

        # Load images
        pre_img  = self._load_rgb(p["pre"])
        post_img = self._load_rgb(p["post"])
        H, W     = pre_img.shape[:2]

        # Build masks
        dmg_mask   = build_damage_mask(p["label"], H, W)
        flood_mask = build_flood_mask_ndwi(post_img)
        change_mask = (dmg_mask > 0).astype(np.uint8)

        # Apply transforms (same spatial ops on both images + masks)
        out = self.transform(
            image=pre_img,
            image2=post_img,
            mask=dmg_mask,
            mask2=flood_mask,
        )

        change_t = torch.from_numpy((out["mask"].numpy() > 0).astype(np.int64))

        return {
            "pre":    out["image"],           # [3, H, W] float32
            "post":   out["image2"],          # [3, H, W] float32
            "damage": out["mask"].long(),     # [H, W]    int64  0-3
            "flood":  out["mask2"].long(),    # [H, W]    int64  0-1
            "change": change_t,               # [H, W]    int64  0-1
            "scene":  Path(p["pre"]).name,
        }

    @staticmethod
    def _load_rgb(path):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pairs = find_scene_pairs([cfg.TIER1_DIR, cfg.TIER3_DIR])
    if not pairs:
        print("No pairs found — check your TIER1_DIR and TIER3_DIR in config.py")
    else:
        train_p, val_p, test_p = split_pairs(pairs)
        print(f"Train: {len(train_p)}  Val: {len(val_p)}  Test: {len(test_p)}")
        ds     = XBDDataset(train_p[:5], is_train=False)
        sample = ds[0]
        print(f"pre shape   : {sample['pre'].shape}")
        print(f"damage vals : {sample['damage'].unique().tolist()}")
        print(f"scene       : {sample['scene']}")