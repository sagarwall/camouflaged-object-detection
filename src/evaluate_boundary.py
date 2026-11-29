
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

from dataset import COD10KDataset
from boundary_aware_unet import BoundaryAwareUNet


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_CSV = PROJECT_ROOT / "data/processed/test_manifest.csv"
CHECKPOINT = PROJECT_ROOT / "checkpoints/boundary_aware_best.pth"

OUTPUT_DIR = PROJECT_ROOT / "outputs/predictions/boundary_aware"
REPORT_DIR = PROJECT_ROOT / "reports"

BATCH_SIZE = 4
THRESHOLD = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("Starting Boundary-Aware U-Net Evaluation...")
    print("Device:", device)

    OUTPUT_DIR = PROJECT_ROOT / "results/predictions/boundary_aware"
    REPORT_DIR = PROJECT_ROOT / "results/reports"

    dataset = COD10KDataset(TEST_CSV)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Total test samples:", len(dataset))

    model = BoundaryAwareUNet().to(device)

    state_dict = torch.load(
        CHECKPOINT,
        map_location=device
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("Boundary-Aware checkpoint loaded successfully!")

    tp = tn = fp = fn = 0
    boundary_tp = boundary_fp = boundary_fn = 0
    saved_images = 0

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            edges = batch["edge"].to(device)

            segmentation, boundary = model(images)

            predictions = (
                torch.sigmoid(segmentation) >= THRESHOLD
            )
            boundary_predictions = (
                torch.sigmoid(boundary) >= THRESHOLD
            )

            targets = masks >= 0.5
            edge_targets = edges >= 0.5

            tp += (predictions & targets).sum().item()
            tn += (~predictions & ~targets).sum().item()
            fp += (predictions & ~targets).sum().item()
            fn += (~predictions & targets).sum().item()

            boundary_tp += (
                boundary_predictions & edge_targets
            ).sum().item()

            boundary_fp += (
                boundary_predictions & ~edge_targets
            ).sum().item()

            boundary_fn += (
                ~boundary_predictions & edge_targets
            ).sum().item()

            # Save first 20 prediction examples
            for i in range(images.size(0)):
                if saved_images >= 20:
                    break

                original = (
                    images[i].cpu().permute(1, 2, 0).numpy()
                )
                original = np.clip(original * 255, 0, 255).astype(
                    np.uint8
                )

                mask_image = (
                    predictions[i, 0].cpu().numpy() * 255
                ).astype(np.uint8)

                boundary_image = (
                    boundary_predictions[i, 0].cpu().numpy() * 255
                ).astype(np.uint8)

                Image.fromarray(original).save(
                    OUTPUT_DIR / f"original_{saved_images + 1}.png"
                )

                Image.fromarray(mask_image).save(
                    OUTPUT_DIR / f"mask_{saved_images + 1}.png"
                )

                Image.fromarray(boundary_image).save(
                    OUTPUT_DIR / f"boundary_{saved_images + 1}.png"
                )

                saved_images += 1

            print(
                f"Evaluated batch {batch_index + 1}/{len(loader)}",
                flush=True
            )

    epsilon = 1e-8

    dice = (2 * tp) / (2 * tp + fp + fn + epsilon)
    iou = tp / (tp + fp + fn + epsilon)
    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)
    f1 = 2 * precision * recall / (precision + recall + epsilon)
    accuracy = (tp + tn) / (tp + tn + fp + fn + epsilon)

    boundary_dice = (
        2 * boundary_tp
        / (2 * boundary_tp + boundary_fp + boundary_fn + epsilon)
    )

    results = f"""
Boundary-Aware U-Net Test Evaluation

Test Samples: {len(dataset)}
Dice Score: {dice:.4f}
IoU: {iou:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}
Accuracy: {accuracy:.4f}
Boundary Dice: {boundary_dice:.4f}

TP: {tp}
TN: {tn}
FP: {fp}
FN: {fn}
"""

    print(results)

    report_path = REPORT_DIR / "boundary_aware_evaluation.txt"

    with open(report_path, "w") as file:
        file.write(results)

    print("Predictions saved in:", OUTPUT_DIR)
    print("Evaluation report saved:", report_path)
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
