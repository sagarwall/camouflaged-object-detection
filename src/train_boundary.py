

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import COD10KDataset
from boundary_aware_unet import BoundaryAwareUNet


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data/processed/train_manifest.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/boundary_aware_best.pth"
REPORT_DIR = PROJECT_ROOT / "reports"

# Training settings
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 0.0001
VALIDATION_RATIO = 0.10
SEED = 42
BOUNDARY_WEIGHT = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dice_loss(predictions, targets):
    predictions = torch.sigmoid(predictions)
    smooth = 1e-6

    intersection = (predictions * targets).sum()
    total = predictions.sum() + targets.sum()

    dice = (2 * intersection + smooth) / (total + smooth)
    return 1 - dice


def calculate_loss(segmentation, boundary, masks, edges):
    bce = nn.BCEWithLogitsLoss()

    loss_bce = bce(segmentation, masks)
    loss_dice = dice_loss(segmentation, masks)
    loss_boundary = bce(boundary, edges)

    total_loss = (
        loss_bce
        + loss_dice
        + BOUNDARY_WEIGHT * loss_boundary
    )

    return total_loss


def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0.0

    for batch_index, batch in enumerate(loader):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        edges = batch["edge"].to(device)

        segmentation, boundary = model(images)

        loss = calculate_loss(
            segmentation, boundary, masks, edges
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_index + 1) % 50 == 0:
            print(
                f"Batch {batch_index + 1}/{len(loader)} "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    return total_loss / len(loader)


def validate(model, loader):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            edges = batch["edge"].to(device)

            segmentation, boundary = model(images)

            loss = calculate_loss(
                segmentation, boundary, masks, edges
            )

            total_loss += loss.item()

    return total_loss / len(loader)


def main():
    set_seed(SEED)

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting Boundary-Aware U-Net Training...")
    print("Device:", device)

    dataset = COD10KDataset(CSV_PATH)

    val_size = int(len(dataset) * VALIDATION_RATIO)
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(SEED)

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator
    )

    train_loader_local = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Total samples:", len(dataset))
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    model = BoundaryAwareUNet().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss = train_one_epoch(
            model, train_loader_local, optimizer
        )

        val_loss = validate(model, val_loader)

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")

        history.append(
            f"Epoch {epoch + 1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Validation Loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("Best checkpoint saved!")

    report_path = REPORT_DIR / "boundary_aware_training.txt"

    with open(report_path, "w") as file:
        file.write("Boundary-Aware U-Net Training Results\n")
        file.write(f"Device: {device}\n")
        file.write(f"Epochs: {EPOCHS}\n")
        file.write(f"Batch Size: {BATCH_SIZE}\n")
        file.write(f"Seed: {SEED}\n\n")
        file.write("\n".join(history))

    print("\nTraining completed!")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Report:", report_path)


if __name__ == "__main__":
    main()

