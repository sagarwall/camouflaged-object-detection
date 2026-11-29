#!/bin/bash

set -e

echo "========================================="
echo "       CAMO-VISION PIPELINE"
echo "========================================="

echo ""
echo "[1/3] Preparing dataset..."
python src/prepare_dataset.py

echo ""
echo "[2/3] Running evaluation..."
python src/evaluate.py

echo ""
echo "[3/3] Starting Streamlit application..."
streamlit run app.py