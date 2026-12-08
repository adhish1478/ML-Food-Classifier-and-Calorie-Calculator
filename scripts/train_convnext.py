"""
NutriVision Modern ConvNeXt-Tiny Fine-Tuning & Evaluation Script.

Trains a modern ConvNeXt-Tiny backbone (Liu et al., CVPR 2022) on the
stratified 2,000+ augmented food image dataset across 100 culinary classes:
- Phase 1 (Warmup): Train custom MLP classification head with frozen backbone.
- Phase 2 (Fine-Tuning): Unfreeze upper ConvNeXt stages with CosineAnnealingLR,
  label smoothing (0.1), online augmentation, and CUDA AMP mixed precision
  (optimized for Windows NVIDIA RTX 3050 GPUs).

Outputs:
- models/convnext_food_classifier.pt (float16 GitHub-safe checkpoint ~55 MB)
- models/convnext_training_metadata.json (training history & test metrics)
- reports/figures/fig_convnext_training_curves.png
- reports/figures/fig_convnext_confusion_matrix.png
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as T

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, classification_report

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.cnn_classifier import build_convnext_classifier, get_optimal_device
from utils.nutrition_db import FOOD_DATABASE


def plot_training_curves(history: dict, test_metrics: dict, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#2563EB", linewidth=2.0)
    ax1.plot(epochs, history["val_loss"], label="Validation Loss", color="#EA580C", linewidth=2.0, linestyle="--")
    ax1.set_title("(A) ConvNeXt-Tiny Cross-Entropy Convergence", fontweight="bold")
    ax1.set_xlabel("Epoch", fontweight="semibold")
    ax1.set_ylabel("Label-Smoothed Loss", fontweight="semibold")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(frameon=True, facecolor="#F8FAFC")

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Top-1 (%)", color="#0284C7", linewidth=2.0)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Top-1 (%)", color="#10B981", linewidth=2.0)
    ax2.axhline(test_metrics["test_top1_acc"], color="#8B5CF6", linestyle=":", linewidth=1.6,
                label=f"Unseen Test Top-1 ({test_metrics['test_top1_acc']:.1f}%)")
    ax2.axhline(test_metrics["test_top3_acc"], color="#059669", linestyle="-.", linewidth=1.6,
                label=f"Unseen Test Top-3 ({test_metrics['test_top3_acc']:.1f}%)")
    ax2.set_title("(B) Classification Accuracy Progression", fontweight="bold")
    ax2.set_xlabel("Epoch", fontweight="semibold")
    ax2.set_ylabel("Accuracy (%)", fontweight="semibold")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves -> {out_path}")


def plot_confusion_summary(y_true: np.ndarray, y_pred: np.ndarray, class_names: list, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Build cuisine-level confusion matrix (readable 7x7 vs crowded 100x100)
    def get_cuisine(idx):
        key = class_names[idx]
        c = FOOD_DATABASE.get(key, {}).get("cuisine", "Global")
        if "South Indian" in c:
            return "South Indian"
        if "Street" in c:
            return "Street Food"
        if "Indian" in c:
            return "North/General Indian"
        if "Asian" in c or "Indo-Chinese" in c or "Middle" in c:
            return "Asian & ME"
        if "Western" in c or "Italian" in c or "Mexican" in c or "Continental" in c:
            return "Western & Cont."
        return "Healthy & Global"

    cuisines = sorted(list({get_cuisine(i) for i in range(len(class_names))}))
    c_to_i = {c: i for i, c in enumerate(cuisines)}
    cm = np.zeros((len(cuisines), len(cuisines)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[c_to_i[get_cuisine(t)], c_to_i[get_cuisine(p)]] += 1

    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    cm_norm = cm / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(8.8, 6.8), dpi=300)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Accuracy (%)", fontweight="semibold")

    ax.set_xticks(np.arange(len(cuisines)))
    ax.set_yticks(np.arange(len(cuisines)))
    ax.set_xticklabels(cuisines, rotation=30, ha="right", fontsize=9.5, fontweight="semibold")
    ax.set_yticklabels(cuisines, fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("Predicted Cuisine Category", fontweight="bold")
    ax.set_ylabel("Ground Truth Cuisine Category", fontweight="bold")
    ax.set_title("ConvNeXt-Tiny Unseen Test Set Confusion Matrix (Grouped by Cuisine)", pad=12, fontweight="bold")

    for i in range(len(cuisines)):
        for j in range(len(cuisines)):
            val = cm_norm[i, j]
            cnt = cm[i, j]
            color = "white" if val > 55 else "#0F172A"
            ax.text(j, i, f"{val:.0f}%\n({cnt})", ha="center", va="center", color=color, fontsize=8, fontweight="semibold")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix -> {out_path}")


def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    correct_top1 = 0
    correct_top3 = 0
    correct_top5 = 0
    total = 0
    all_true, all_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

            max_k = min(5, logits.size(1))
            _, topk_idx = torch.topk(logits, max_k, dim=1)
            correct_top1 += (topk_idx[:, 0] == labels).sum().item()
            correct_top3 += (topk_idx[:, :min(3, max_k)] == labels.unsqueeze(1)).any(dim=1).sum().item()
            correct_top5 += (topk_idx == labels.unsqueeze(1)).any(dim=1).sum().item()

            all_true.extend(labels.cpu().numpy())
            all_pred.extend(topk_idx[:, 0].cpu().numpy())

    return {
        "loss": total_loss / max(1, total),
        "top1": correct_top1 / max(1, total),
        "top3": correct_top3 / max(1, total),
        "top5": correct_top5 / max(1, total),
        "y_true": np.array(all_true),
        "y_pred": np.array(all_pred),
    }


def train(args):
    device = get_optimal_device()
    use_amp = (device.type == "cuda")
    print("=" * 72)
    print(f"NutriVision ConvNeXt-Tiny Fine-Tuning Pipeline")
    print(f"Compute Device: {device} | CUDA Mixed Precision (AMP): {use_amp}")
    print("=" * 72)

    train_dir = os.path.join(args.split_dir, "train_augmented")
    val_dir = os.path.join(args.split_dir, "val")
    test_dir = os.path.join(args.split_dir, "test")

    for d in (train_dir, val_dir, test_dir):
        if not os.path.isdir(d):
            print(f"ERROR: Missing split directory {d}")
            print("Run `python scripts/build_2k_food_dataset.py` and `python scripts/augment_dataset.py` first.")
            sys.exit(1)

    train_tfms = T.Compose([
        T.RandomResizedCrop(224, scale=(0.80, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tfms = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tfms)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tfms)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"Loaded Dataset -> Classes: {num_classes} | Train (Augmented): {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    # On Windows, DataLoader multiprocessing uses 'spawn', duplicating PyTorch in RAM per worker.
    # Defaulting to 0 workers on Windows prevents 90%+ RAM spikes while keeping GPU fed.
    num_workers = args.workers if os.name != "nt" else 0
    pin_mem = (device.type == "cuda")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)

    model = build_convnext_classifier(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None
    save_path = os.path.join(PROJECT_ROOT, "models", "convnext_food_classifier.pt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Phase 1: Warm up head (backbone frozen)
    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-2)
    t_start = time.time()

    total_epochs = args.warmup_epochs + args.finetune_epochs
    for epoch in range(1, total_epochs + 1):
        if epoch == args.warmup_epochs + 1:
            print("\n[Phase 2] Unfreezing ConvNeXt upper stages (features[4:]) for full fine-tuning...")
            for idx, block in enumerate(model.features):
                if idx >= 4:
                    for p in block.parameters():
                        p.requires_grad = True
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=2e-4,
                weight_decay=1e-2
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.finetune_epochs))

        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * labels.size(0)
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_total += labels.size(0)

        if epoch > args.warmup_epochs:
            scheduler.step()

        tr_loss = running_loss / max(1, running_total)
        tr_acc = running_correct / max(1, running_total)

        val_res = evaluate_loader(model, val_loader, criterion, device, use_amp)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_res["loss"])
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_res["top1"])

        phase = "Warmup" if epoch <= args.warmup_epochs else "FineTune"
        print(
            f"[{phase:8s}] Epoch {epoch:02d}/{total_epochs:02d} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:5.1f}% | "
            f"Val Loss: {val_res['loss']:.4f} Top-1: {val_res['top1']*100:5.1f}% Top-3: {val_res['top3']*100:5.1f}%"
        )

        if val_res["top1"] > best_val_acc:
            best_val_acc = val_res["top1"]
            best_state = {k: v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        torch.save({
            "state_dict": best_state,
            "class_names": class_names,
            "architecture": "convnext_tiny",
            "best_val_acc": best_val_acc,
        }, save_path)
        # Reload best weights for unseen test evaluation
        fp32_state = {k: v.float() if torch.is_floating_point(v) else v for k, v in best_state.items()}
        model.load_state_dict(fp32_state)
        model.to(device)

    test_res = evaluate_loader(model, test_loader, criterion, device, use_amp)
    macro_f1 = float(f1_score(test_res["y_true"], test_res["y_pred"], average="macro", zero_division=0))

    test_metrics = {
        "architecture": "ConvNeXt-Tiny (Fine-Tuned) + Google SigLIP",
        "num_classes": num_classes,
        "train_augmented_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "best_val_top1_acc": round(best_val_acc * 100.0, 2),
        "test_top1_acc": round(test_res["top1"] * 100.0, 2),
        "test_top3_acc": round(test_res["top3"] * 100.0, 2),
        "test_top5_acc": round(test_res["top5"] * 100.0, 2),
        "test_macro_f1": round(macro_f1 * 100.0, 2),
        "training_time_sec": round(time.time() - t_start, 1),
        "history": history,
        "class_names": class_names,
    }

    meta_path = os.path.join(PROJECT_ROOT, "models", "convnext_training_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(test_metrics, f, indent=2)

    plot_training_curves(
        history,
        test_metrics,
        os.path.join(PROJECT_ROOT, "reports", "figures", "fig_convnext_training_curves.png")
    )
    plot_confusion_summary(
        test_res["y_true"],
        test_res["y_pred"],
        class_names,
        os.path.join(PROJECT_ROOT, "reports", "figures", "fig_convnext_confusion_matrix.png")
    )

    print("\n" + "=" * 72)
    print("ConvNeXt-Tiny Training & Unseen Test Evaluation Complete!")
    print("=" * 72)
    print(f"Best Val Top-1 Accuracy:    {test_metrics['best_val_top1_acc']:.2f}%")
    print(f"Unseen Test Top-1 Accuracy: {test_metrics['test_top1_acc']:.2f}%")
    print(f"Unseen Test Top-3 Accuracy: {test_metrics['test_top3_acc']:.2f}%")
    print(f"Unseen Test Top-5 Accuracy: {test_metrics['test_top5_acc']:.2f}%")
    print(f"Unseen Test Macro F1-Score: {test_metrics['test_macro_f1']:.2f}%")
    print(f"Checkpoint saved -> {save_path}")
    print(f"Metadata saved   -> {meta_path}")
    print("Next step: streamlit run app.py")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ConvNeXt-Tiny on 2k+ augmented food images.")
    parser.add_argument("--split-dir", default=os.path.join(PROJECT_ROOT, "data", "food_dataset_split"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--finetune-epochs", type=int, default=14)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
