
import os
import torch
from torch.utils.data import DataLoader

from dataset import COD10KDataset
from attention_unet import AttentionUNet


# Configuration
CSV_PATH = "data/processed/test_manifest.csv"
CHECKPOINT_PATH = "checkpoints/attention_unet_best.pth"

BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    print("Starting Attention U-Net Evaluation...")
    print("Device:", DEVICE)

    # Load test dataset
    dataset = COD10KDataset(CSV_PATH)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Total test samples:", len(dataset))

    # Load model
    model = AttentionUNet().to(DEVICE)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint)
    model.eval()

    print("Attention U-Net checkpoint loaded successfully!")

    # Metric counters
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

            predictions = torch.sigmoid(outputs) >= 0.5
            targets = masks >= 0.5

            total_tp += (predictions & targets).sum().item()
            total_fp += (predictions & ~targets).sum().item()
            total_fn += (~predictions & targets).sum().item()
            total_tn += (~predictions & ~targets).sum().item()

            print(
                f"Evaluated batch "
                f"{batch_idx + 1}/{len(loader)}"
            )

    # Calculate metrics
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

    print("\n========== ATTENTION U-NET RESULTS ==========")

    print(f"Dice Score : {dice:.4f}")
    print(f"IoU        : {iou:.4f}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1 Score   : {f1:.4f}")
    print(f"Accuracy   : {accuracy:.4f}")

    print("=============================================")


if __name__ == "__main__":
    main()
