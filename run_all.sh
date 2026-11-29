
#!/bin/bash

set -e

echo "========================================="
echo "          CAMO-VISION PIPELINE"
echo "========================================="

# Check dataset
if [ ! -d "data/raw/COD10K-v3" ]; then
    echo "ERROR: COD10K-v3 dataset not found."
    echo "Please place the dataset inside:"
    echo "data/raw/COD10K-v3/"
    exit 1
fi

# Check checkpoints
if [ ! -f "checkpoints/unet_best.pth" ] || \
   [ ! -f "checkpoints/attention_unet_best.pth" ] || \
   [ ! -f "checkpoints/boundary_aware_best.pth" ]; then
    echo "ERROR: One or more model checkpoints are missing."
    echo "Please download checkpoints_bundle.zip using the README instructions."
    echo "Extract all three .pth files into the checkpoints/ folder."
    exit 1
fi

echo ""
echo "[1/4] Preparing dataset manifests..."
python src/prepare_dataset.py

echo ""
echo "[2/4] Evaluating U-Net..."
python src/evaluate.py

echo ""
echo "[3/4] Evaluating Attention U-Net..."
python src/evaluate_attention.py

echo ""
echo "[4/4] Evaluating Boundary-Aware U-Net..."
python src/evaluate_boundary.py

echo ""
echo "========================================="
echo "     ALL EVALUATIONS COMPLETED!"
echo "========================================="
echo "Reports saved in results/reports/"
echo "Predictions saved in results/predictions/"
