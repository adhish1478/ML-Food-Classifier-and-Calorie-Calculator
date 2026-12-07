"""
NutriVision Stratified Data Split & Image Augmentation Pipeline.

1. Performs a strictly stratified Train / Validation / Test split (75% / 15% / 10%)
   on raw images BEFORE augmentation so zero augmented leakage enters val/test sets.
2. Expands the training split via explicit PyTorch geometric and photometric
   data augmentation (RandomHorizontalFlip, RandomRotation, RandomResizedCrop,
   ColorJitter, RandomPerspective, GaussianBlur) up to a balanced minimum target
   per class (e.g., 75+ images/class -> 7,500+ training samples).
3. Generates a visual augmentation showcase figure for academic evaluation.
"""

import os
import sys
import json
import random
import shutil
import argparse
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torchvision.transforms as T

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.nutrition_db import FOOD_CLASSES, FOOD_DATABASE


def get_named_augmentations():
    """
    Defines distinct, realistic culinary camera augmentations so every augmented
    copy models real-world variations (lighting, framing, hand tilt, camera zoom).
    """
    return [
        (
            "Horizontal Flip + Tilt",
            T.Compose([
                T.RandomHorizontalFlip(p=1.0),
                T.RandomRotation(degrees=15),
                T.Resize((256, 256)),
            ])
        ),
        (
            "Zoom Crop + Warm Lighting",
            T.Compose([
                T.RandomResizedCrop(256, scale=(0.70, 0.92), ratio=(0.88, 1.12)),
                T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
            ])
        ),
        (
            "Perspective + Affine Shift",
            T.Compose([
                T.Resize((256, 256)),
                T.RandomPerspective(distortion_scale=0.20, p=1.0),
                T.RandomAffine(degrees=10, translate=(0.06, 0.06)),
            ])
        ),
        (
            "Exposure Jitter + Blur",
            T.Compose([
                T.Resize((256, 256)),
                T.ColorJitter(brightness=0.30, contrast=0.20, saturation=0.30),
                T.GaussianBlur(kernel_size=3, sigma=(0.2, 1.1)),
                T.RandomHorizontalFlip(p=0.5),
            ])
        ),
        (
            "Close-Up Macro + Rotation",
            T.Compose([
                T.RandomResizedCrop(256, scale=(0.62, 0.85)),
                T.RandomRotation(degrees=22),
                T.ColorJitter(brightness=0.15, contrast=0.15),
            ])
        ),
    ]


def save_augmentation_visual(sample_img_path: str, class_label: str, stats: dict, out_fig_path: str):
    """
    Generates an educational comparison figure showing original image, 4 augmented
    variants, and dataset split sizes before vs. after augmentation.
    """
    os.makedirs(os.path.dirname(out_fig_path), exist_ok=True)
    img = Image.open(sample_img_path).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    aug_transforms = get_named_augmentations()

    fig = plt.figure(figsize=(14, 7.2), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.18)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img)
    ax0.set_title(f"Original Photo\n({class_label})", fontsize=10, fontweight="bold")
    ax0.axis("off")

    positions = [(0, 1), (0, 2), (1, 0), (1, 1)]
    for pos, (name, tfm) in zip(positions, aug_transforms[:4]):
        ax = fig.add_subplot(gs[pos[0], pos[1]])
        aug_im = tfm(img)
        ax.imshow(aug_im)
        ax.set_title(f"Aug: {name}", fontsize=9.5, fontweight="semibold")
        ax.axis("off")

    ax_bar = fig.add_subplot(gs[1, 2])
    labels = ["Raw\nTrain", "Augmented\nTrain", "Val\n(Unseen)", "Test\n(Unseen)"]
    counts = [
        stats["raw_train_images"],
        stats["augmented_train_images"],
        stats["val_images"],
        stats["test_images"],
    ]
    colors = ["#64748B", "#0284C7", "#10B981", "#8B5CF6"]
    bars = ax_bar.bar(labels, counts, color=colors, width=0.55)
    for b in bars:
        h = b.get_height()
        ax_bar.text(b.get_x() + b.get_width() / 2.0, h + max(1, max(counts)) * 0.02, f"{int(h):,}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_bar.set_title("Stratified Split + Augmentation Scale", fontsize=10, fontweight="bold")
    ax_bar.set_ylabel("Image Count", fontsize=9)
    ax_bar.set_ylim(0, max(10, max(counts) * 1.18))
    ax_bar.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle("NutriVision Data Augmentation Pipeline (Zero Val/Test Leakage)", fontsize=13, fontweight="bold", y=0.98)
    plt.savefig(out_fig_path, bbox_inches="tight")
    plt.close()
    print(f"Saved augmentation showcase figure -> {out_fig_path}")


def prepare_and_augment(
    raw_dir: str,
    split_dir: str,
    aug_factor: int = 4,
    min_train_per_class: int = 75,
    seed: int = 42
):
    rng = random.Random(seed)
    aug_pipelines = get_named_augmentations()

    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)

    train_raw_dir = os.path.join(split_dir, "train_raw")
    train_aug_dir = os.path.join(split_dir, "train_augmented")
    val_dir = os.path.join(split_dir, "val")
    test_dir = os.path.join(split_dir, "test")

    for d in (train_raw_dir, train_aug_dir, val_dir, test_dir):
        os.makedirs(d, exist_ok=True)

    stats = {
        "num_classes": 0,
        "raw_total_images": 0,
        "raw_train_images": 0,
        "augmented_train_images": 0,
        "val_images": 0,
        "test_images": 0,
        "per_class": {}
    }

    sample_showcase = None

    for food_key in FOOD_CLASSES:
        src_class_dir = os.path.join(raw_dir, food_key)
        if not os.path.isdir(src_class_dir):
            continue
        files = sorted([
            f for f in os.listdir(src_class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        if len(files) < 3:
            continue

        stats["num_classes"] += 1
        stats["raw_total_images"] += len(files)

        rng.shuffle(files)
        n = len(files)
        n_val = max(1, int(round(0.15 * n)))
        n_test = max(1, int(round(0.10 * n)))
        n_train = max(1, n - n_val - n_test)

        train_files = files[:n_train]
        val_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]

        for subdir in (train_raw_dir, train_aug_dir, val_dir, test_dir):
            os.makedirs(os.path.join(subdir, food_key), exist_ok=True)

        for f in val_files:
            shutil.copy2(os.path.join(src_class_dir, f), os.path.join(val_dir, food_key, f))
        for f in test_files:
            shutil.copy2(os.path.join(src_class_dir, f), os.path.join(test_dir, food_key, f))

        aug_count = 0
        for f in train_files:
            src_fp = os.path.join(src_class_dir, f)
            shutil.copy2(src_fp, os.path.join(train_raw_dir, food_key, f))

            if sample_showcase is None and food_key in ("masala_dosa", "chicken_biryani", "pizza", "burger"):
                sample_showcase = (src_fp, FOOD_DATABASE[food_key]["display_name"])

            try:
                with Image.open(src_fp) as im:
                    rgb = im.convert("RGB")
                    stem = os.path.splitext(f)[0]
                    rgb.resize((256, 256), Image.Resampling.LANCZOS).save(
                        os.path.join(train_aug_dir, food_key, f"{stem}_orig.jpg"), "JPEG", quality=88
                    )
                    aug_count += 1

                    for a_i in range(aug_factor):
                        _, tfm = aug_pipelines[a_i % len(aug_pipelines)]
                        aug_img = tfm(rgb)
                        aug_img.save(
                            os.path.join(train_aug_dir, food_key, f"{stem}_aug{a_i+1}.jpg"), "JPEG", quality=85
                        )
                        aug_count += 1
            except Exception:
                continue

        extra_i = 0
        while aug_count < min_train_per_class and train_files:
            src_fp = os.path.join(src_class_dir, train_files[extra_i % len(train_files)])
            try:
                with Image.open(src_fp) as im:
                    rgb = im.convert("RGB")
                    _, tfm = aug_pipelines[extra_i % len(aug_pipelines)]
                    aug_img = tfm(rgb)
                    aug_img.save(
                        os.path.join(train_aug_dir, food_key, f"{food_key}_bal_{extra_i:03d}.jpg"),
                        "JPEG", quality=85
                    )
                    aug_count += 1
            except Exception:
                pass
            extra_i += 1
            if extra_i > 200:
                break

        stats["raw_train_images"] += len(train_files)
        stats["augmented_train_images"] += aug_count
        stats["val_images"] += len(val_files)
        stats["test_images"] += len(test_files)
        stats["per_class"][food_key] = {
            "raw_train": len(train_files),
            "aug_train": aug_count,
            "val": len(val_files),
            "test": len(test_files),
        }

    stats_path = os.path.join(PROJECT_ROOT, "data", "dataset_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    if sample_showcase is None:
        fallback = os.path.join(PROJECT_ROOT, "sample_images", "biryani.jpg")
        if os.path.exists(fallback):
            sample_showcase = (fallback, "Chicken Biryani")

    if sample_showcase is not None:
        save_augmentation_visual(
            sample_showcase[0],
            sample_showcase[1],
            stats,
            os.path.join(PROJECT_ROOT, "reports", "figures", "fig_augmentation_pipeline.png")
        )

    print("\n" + "=" * 72)
    print("Stratified Split & Data Augmentation Complete")
    print("=" * 72)
    print(f"Classes processed:          {stats['num_classes']}")
    print(f"Total Raw Images:           {stats['raw_total_images']:,}")
    print(f"Train Raw Images (75%):     {stats['raw_train_images']:,}")
    print(f"Train Augmented Images:     {stats['augmented_train_images']:,}")
    print(f"Validation Images (15%):    {stats['val_images']:,} (strictly unaugmented)")
    print(f"Test Images (10%):          {stats['test_images']:,} (strictly unaugmented)")
    print(f"Stats saved -> {stats_path}")
    print("Next step: python scripts/train_convnext.py")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Split & augment the 2k+ NutriVision image dataset.")
    parser.add_argument("--raw-dir", default=os.path.join(PROJECT_ROOT, "data", "food_images_raw"))
    parser.add_argument("--split-dir", default=os.path.join(PROJECT_ROOT, "data", "food_dataset_split"))
    parser.add_argument("--aug-factor", type=int, default=4, help="Augmented copies per training image (default: 4)")
    parser.add_argument("--min-per-class", type=int, default=75, help="Minimum augmented train samples per class")
    args = parser.parse_args()

    if not os.path.isdir(args.raw_dir) or not os.listdir(args.raw_dir):
        print(f"ERROR: Raw image directory not found or empty: {args.raw_dir}")
        print("Run `python scripts/build_2k_food_dataset.py` first.")
        sys.exit(1)

    prepare_and_augment(
        args.raw_dir,
        args.split_dir,
        aug_factor=args.aug_factor,
        min_train_per_class=args.min_per_class
    )


if __name__ == "__main__":
    main()
