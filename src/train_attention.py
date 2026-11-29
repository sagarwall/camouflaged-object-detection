
import os
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from dataset import COD10KDataset
from attention_unet import AttentionUNet


# ---------------- CONFIGURATION ----------------

CSV_PATH = "data/processed/train_manifest.csv"
CHECKPOINT_DIR = "checkpoints"

BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 1e-4
VALIDATION_RATIO = 0.10
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ---------------- DICE LOSS ----------------

def dice_loss(predictions, targets):

    predictions = torch.sigmoid(predictions)

    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (predictions * targets).sum()

    dice = (2.0 * intersection + 1e-7) / (
        predictions.sum() + targets.sum() + 1e-7
    )

    return 1.0 - dice


# ---------------- COMBINED LOSS ----------------

def combined_loss(predictions, targets):

    bce = nn.BCEWithLogitsLoss()(predictions, targets)

    d_loss = dice_loss(predictions, targets)

    return bce + d_loss


# ---------------- MAIN TRAINING ----------------

def main():

    print("Starting Attention U-Net Training...")
    print("Device:", DEVICE)

    torch.manual_seed(SEED)

    # Load dataset
    dataset = COD10KDataset(CSV_PATH)

    val_size = int(len(dataset) * VALIDATION_RATIO)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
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

    print("Training samples:", train_size)
    print("Validation samples:", val_size)

    # Initialize model
    model = AttentionUNet().to(DEVICE)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    # Training loop
    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):

            images = batch["image"].to(DEVICE)
            masks = batch["mask"].to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            # Handle models returning multiple outputs
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

            loss = combined_loss(outputs, masks)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"Epoch [{epoch+1}/{EPOCHS}] "
                    f"Batch [{batch_idx+1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for batch in val_loader:

                images = batch["image"].to(DEVICE)
                masks = batch["mask"].to(DEVICE)

                outputs = model(images)

                if isinstance(outputs, (tuple, list)):
                    outputs = outputs[0]

                loss = combined_loss(outputs, masks)

                val_loss += loss.item()

                outputs = model(images)

                if isinstance(outputs, (tuple, list)):
                    outputs = outputs[0]

                loss = combined_loss(outputs, masks)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print("\n------------------------------")
        print(f"Epoch: {epoch+1}/{EPOCHS}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print("------------------------------\n")

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                os.path.join(
                    CHECKPOINT_DIR,
                    "attention_unet_best.pth"
                )
            )

            print("Best Attention U-Net checkpoint saved!")

    print("Attention U-Net Training Completed!")
    print("Best Validation Loss:", best_val_loss)


if __name__ == "__main__":
    main()
