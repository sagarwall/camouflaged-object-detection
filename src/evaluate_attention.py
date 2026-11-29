
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import COD10KDataset
from attention_unet import AttentionUNet


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_ROOT / "data/processed/test_manifest.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/attention_unet_best.pth"
REPORT_DIR = PROJECT_ROOT / "results/reports"

# Evaluation settings
BATCH_SIZE = 4
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    print("Starting Attention U-Net Evaluation...")
    print("Device:", DEVICE)

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Test manifest not found: {CSV_PATH}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    dataset = COD10KDataset(str(CSV_PATH))

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Total test samples:", len(dataset))

    model = AttentionUNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint)
    model.eval()

    print("Attention U-Net checkpoint loaded successfully!")

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    with torch.no_grad():

        for batch_idx, batch in enumerate(loader):

            images = batch["image"].to(DEVICE)
            masks = batch["mask"].to(DEVICE)

            outputs = model(images)

            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

            predictions = torch.sigmoid(outputs) >= THRESHOLD
            targets = masks >= 0.5

            total_tp += (predictions & targets).sum().item()
            total_fp += (predictions & ~targets).sum().item()
            total_fn += (~predictions & targets).sum().item()
            total_tn += (~predictions & ~targets).sum().item()

            print(
                f"Evaluated batch {batch_idx + 1}/{len(loader)}"
            )

    epsilon = 1e-7

    dice = (2 * total_tp + epsilon) / (
        2 * total_tp + total_fp + total_fn + epsilon
    )

    iou = (total_tp + epsilon) / (
        total_tp + total_fp + total_fn + epsilon
    )

    precision = (total_tp + epsilon) / (
        total_tp + total_fp + epsilon
    )

    recall = (total_tp + epsilon) / (
        total_tp + total_fn + epsilon
    )

    f1 = (2 * precision * recall) / (
        precision + recall + epsilon
    )

    accuracy = (total_tp + total_tn) / (
        total_tp + total_fp + total_fn + total_tn + epsilon
    )

    report = f"""
========================================
    ATTENTION U-NET TEST EVALUATION
========================================

Model: Attention U-Net
Device: {DEVICE}
Checkpoint: {CHECKPOINT_PATH.name}

Total Test Samples: {len(dataset)}
Batch Size: {BATCH_SIZE}
Threshold: {THRESHOLD}

--------------- RESULTS ----------------

Dice Score      : {dice:.4f}
IoU Score       : {iou:.4f}
Precision       : {precision:.4f}
Recall          : {recall:.4f}
F1 Score        : {f1:.4f}
Accuracy        : {accuracy:.4f}

--------------- CONFUSION MATRIX --------

True Positives  : {total_tp}
True Negatives  : {total_tn}
False Positives : {total_fp}
False Negatives : {total_fn}

========================================
"""

    print(report)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "attention_unet_evaluation.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    print("Evaluation completed successfully!")
    print("Report saved at:", report_path)


if __name__ == "__main__":
    main()
