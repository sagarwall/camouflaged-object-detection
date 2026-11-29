
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from PIL import Image

from dataset import COD10KDataset
from unet import UNet


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_ROOT / "data/processed/test_manifest.csv"

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/unet_best.pth"

PREDICTION_DIR = PROJECT_ROOT / "results/predictions/unet"

REPORT_DIR = PROJECT_ROOT / "results/reports"


# ==========================================
# CONFIGURATION
# ==========================================

BATCH_SIZE = 4
THRESHOLD = 0.5
MAX_SAVED_IMAGES = 20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# MAIN EVALUATION FUNCTION
# ==========================================

def main():

    print("\nStarting U-Net Test Evaluation...")
    print("Device:", DEVICE)

    # Check dataset and checkpoint files
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset CSV not found: {CSV_PATH}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Load complete test dataset
    dataset = COD10KDataset(CSV_PATH)

    test_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Total test samples:", len(dataset))
    print("Total batches:", len(test_loader))

    # ======================================
    # LOAD MODEL
    # ======================================

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("U-Net checkpoint loaded successfully!")

    # ======================================
    # INITIALIZE METRICS
    # ======================================

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    total_loss = 0.0

    criterion = nn.BCEWithLogitsLoss()

    # Create output directories
    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_images = 0

    # ======================================
    # TEST EVALUATION
    # ======================================

    with torch.no_grad():

        for batch_idx, batch in enumerate(test_loader):

            images = batch["image"].to(DEVICE)
            masks = batch["mask"].to(DEVICE)

            # Forward pass
            outputs = model(images)

            # Convert logits into probabilities
            probabilities = torch.sigmoid(outputs)

            # Generate binary predictions
            predictions = (
                probabilities >= THRESHOLD
            ).float()

            # Calculate BCE loss
            bce_loss = criterion(outputs, masks)

            # Calculate Dice loss
            intersection = (
                probabilities * masks
            ).sum()

            dice_loss = 1 - (
                (2 * intersection + 1e-6) /
                (
                    probabilities.sum()
                    + masks.sum()
                    + 1e-6
                )
            )

            total_loss += (
                bce_loss + dice_loss
            ).item()

            # ==================================
            # CONFUSION MATRIX
            # ==================================

            tp += (
                (predictions == 1) & (masks == 1)
            ).sum().item()

            tn += (
                (predictions == 0) & (masks == 0)
            ).sum().item()

            fp += (
                (predictions == 1) & (masks == 0)
            ).sum().item()

            fn += (
                (predictions == 0) & (masks == 1)
            ).sum().item()

            # ==================================
            # SAVE PREDICTION IMAGES
            # ==================================

            for i in range(images.size(0)):

                if saved_images >= MAX_SAVED_IMAGES:
                    break

                # Original image
                image = (
                    images[i]
                    .cpu()
                    .numpy()
                    .transpose(1, 2, 0) * 255
                ).clip(0, 255).astype(np.uint8)

                # Ground truth mask
                ground_truth = (
                    masks[i, 0]
                    .cpu()
                    .numpy() * 255
                ).astype(np.uint8)

                # Predicted mask
                predicted_mask = (
                    predictions[i, 0]
                    .cpu()
                    .numpy() * 255
                ).astype(np.uint8)

                # Convert masks to RGB
                gt_rgb = np.stack(
                    [ground_truth] * 3,
                    axis=-1
                )

                pred_rgb = np.stack(
                    [predicted_mask] * 3,
                    axis=-1
                )

                # Original | Ground Truth | Prediction
                comparison = np.concatenate(
                    [image, gt_rgb, pred_rgb],
                    axis=1
                )

                Image.fromarray(comparison).save(
                    PREDICTION_DIR /
                    f"comparison_{saved_images + 1:03d}.png"
                )

                saved_images += 1

            print(
                f"Evaluated batch {batch_idx + 1}/{len(test_loader)}",
                flush=True
            )

    # ======================================
    # CALCULATE FINAL METRICS
    # ======================================

    epsilon = 1e-8

    dice = (
        2 * tp
    ) / (
        2 * tp + fp + fn + epsilon
    )

    iou = (
        tp
    ) / (
        tp + fp + fn + epsilon
    )

    precision = (
        tp
    ) / (
        tp + fp + epsilon
    )

    recall = (
        tp
    ) / (
        tp + fn + epsilon
    )

    f1_score = (
        2 * precision * recall
    ) / (
        precision + recall + epsilon
    )

    accuracy = (
        tp + tn
    ) / (
        tp + tn + fp + fn + epsilon
    )

    avg_loss = total_loss / len(test_loader)

    # ======================================
    # GENERATE EVALUATION REPORT
    # ======================================

    report = f"""
========================================
          U-NET TEST REPORT
========================================

Model: U-Net
Checkpoint: checkpoints/unet_best.pth
Device: {DEVICE}

Total Test Samples: {len(dataset)}
Batch Size: {BATCH_SIZE}

Threshold: {THRESHOLD}

--------------- RESULTS ----------------

Test Loss       : {avg_loss:.4f}
Dice Score      : {dice:.4f}
IoU Score       : {iou:.4f}
Precision       : {precision:.4f}
Recall          : {recall:.4f}
F1 Score        : {f1_score:.4f}
Accuracy        : {accuracy:.4f}

--------------- CONFUSION MATRIX --------

True Positives  : {int(tp)}
True Negatives  : {int(tn)}
False Positives : {int(fp)}
False Negatives : {int(fn)}

Saved Prediction Images: {saved_images}

========================================
"""

    print(report)

    # Save report
    report_path = (
        REPORT_DIR / "unet_evaluation.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("Evaluation completed successfully!")

    print("Report saved at:", report_path)

    print("Predictions saved at:", PREDICTION_DIR)


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":
    main()
