
# CAMO-VISION
### Camouflaged Object Detection and Segmentation using Deep Learning

CAMO-VISION is a deep learning-based computer vision project for detecting and segmenting camouflaged objects from images.

The project uses the CAM subset of the COD10K dataset and evaluates three segmentation architectures:

- U-Net
- Attention U-Net
- Boundary-Aware U-Net

A Streamlit-based web application is also provided for interactive image upload and camouflaged object segmentation.

---

## 1. Project Overview

Camouflaged objects are difficult to detect because their appearance, texture, and color can closely resemble the surrounding environment.

This project addresses the problem using semantic segmentation, where the model predicts the object region at pixel level.

### Key Features

- Image preprocessing
- Pixel-level camouflaged object segmentation
- Segmentation mask generation
- Detection overlay
- Pixel probability map
- Boundary extraction
- Comparison of multiple segmentation architectures
- Interactive Streamlit web interface

---

## 2. Dataset

### COD10K Dataset

The project uses the CAM subset of the COD10K dataset for camouflaged object segmentation.

Only CAM images are used for training and testing.

### Dataset Statistics

| Split | CAM Images |
|---|---:|
| Training data | 3040 |
| Validation data | 304 |
| Test data | 2026 |

The training set is divided into training and validation subsets using a 90:10 split with random seed 42.

### Dataset Structure

```text
COD10K-v3/
├── Train/
│   ├── Image/
│   ├── GT_Object/
│   └── GT_Edge/
│
└── Test/
    ├── Image/
    ├── GT_Object/
    └── GT_Edge/
```

---

## 3. Preprocessing

Input images and ground-truth masks are resized to 256 × 256 pixels.

Images are converted to tensors and normalized before being passed to the neural network.

The segmentation masks are treated as binary foreground/background masks.

---

## 4. Models

Three segmentation architectures were implemented and evaluated.

### U-Net

The baseline U-Net architecture uses an encoder-decoder structure with skip connections to preserve spatial information during segmentation.

Parameters: 7,765,985

### Attention U-Net

Attention U-Net extends the basic U-Net by introducing attention mechanisms in the decoder path to focus on relevant image regions.

Parameters: 7,854,717

### Boundary-Aware U-Net

Boundary-Aware U-Net extends the segmentation architecture with an additional boundary prediction branch.

The model produces:
- Segmentation prediction
- Boundary prediction

Parameters: 7,854,750

---

## 5. Training Configuration

| Configuration | Value |
|---|---|
| Input size | 256 × 256 |
| Batch size | 4 |
| Validation split | 10% |
| Random seed | 42 |
| Primary segmentation model | U-Net |
| Loss | BCE + Dice |
| Optimizer | Adam |

The Boundary-Aware U-Net additionally uses a boundary loss component.

---

## 6. Results

The models were evaluated on the COD10K CAM test subset.

| Metric | U-Net | Attention U-Net | Boundary-Aware U-Net |
|---|---:|---:|---:|
| Dice | **0.4231** | 0.4114 | 0.3453 |
| IoU | **0.2683** | 0.2589 | 0.2087 |
| Precision | **0.4073** | 0.3973 | 0.3038 |
| Recall | **0.4402** | 0.4265 | 0.3998 |
| F1 | **0.4231** | 0.4114 | 0.3453 |
| Accuracy | **0.8913** | 0.8895 | 0.8627 |

### Best Performing Model

Based on the reported segmentation metrics, U-Net achieved the best overall performance among the three evaluated models.

Its main results are:

- Dice: **0.4231**
- IoU: **0.2683**
- Precision: **0.4073**
- Recall: **0.4402**
- F1-score: **0.4231**
- Accuracy: **0.8913**

---

## 7. Project Structure

```text
computer vision project/
│
├── app.py
├── README.md
├── requirements.txt
├── run_all.sh
│
├── src/
│   ├── dataset.py
│   ├── prepare_dataset.py
│   ├── unet.py
│   ├── attention_unet.py
│   ├── boundary_aware_unet.py
│   ├── train_model.py
│   ├── train_attention.py
│   ├── train_boundary.py
│   └── evaluate.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── checkpoints/
│   ├── unet_best.pth
│   ├── attention_unet_best.pth
│   └── boundary_aware_best.pth
│
├── outputs/
│   └── predictions/
│
├── reports/
│   ├── unet_evaluation.txt
│   └── boundary_aware_evaluation.txt
│
└── samples/
```

Large datasets, model checkpoints, and virtual environments should not be included in the final public GitHub repository or submission ZIP unless explicitly required.

---

## 8. Installation

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 9. Running the Application

The project includes a Streamlit web interface.

Run:

```bash
streamlit run app.py
```

The application allows the user to:

1. Upload an image.
2. Select a segmentation model.
3. Run detection.
4. View the original image.
5. View the segmentation mask.
6. View the detection overlay.
7. View the probability map.
8. Analyse detected object area.
9. Perform boundary analysis.
10. Download generated results.

---

## 10. Dataset Preparation

To generate the processed dataset manifests:

```bash
python src/prepare_dataset.py
```

The script generates the processed training and testing manifests used by the data pipeline.

---

## 11. Model Evaluation

The evaluation pipeline can be run using:

```bash
python src/evaluate.py
```

Evaluation results are saved in the reports directory and prediction visualizations are stored under outputs/predictions/.

---

## 12. Reproducibility

Experiments use random seed 42.

The main training configuration uses a batch size of 4 and a 10% validation split.

For reproducibility, use the same dataset subset, preprocessing resolution, random seed, and model configuration.

---

## 13. Hardware and Runtime

### Development Environment

- Operating System: Windows
- Python: 3.11
- CPU: Intel-based laptop CPU
- GPU: Intel Iris Xe integrated graphics
- RAM: 16 GB
- Primary local training environment: CPU

GPU-based testing was also performed in Google Colab using a Tesla T4.

Training and evaluation runtime depends on the selected model and hardware.

---

## 14. Limitations

The current system has several limitations:

- Camouflaged objects remain difficult to segment because object and background appearance can be highly similar.
- The models are computationally expensive to train on CPU-only hardware.
- Boundary-aware segmentation did not outperform the baseline U-Net in the current experiments.
- The current system is designed for image-based segmentation rather than real-time video processing.

---

## 15. Future Work

Possible improvements include:

- Training for more epochs with stronger GPU resources.
- Advanced data augmentation.
- Multi-scale feature extraction.
- Improved boundary supervision.
- Transformer-based segmentation architectures.
- Better post-processing techniques.
- Real-time video-based camouflaged object detection.

---

## 16. Outputs

The project generates:

- Segmentation masks
- Detection overlays
- Probability maps
- Boundary maps
- Evaluation reports
- Model checkpoints

Example output directories:

```text
outputs/
└── predictions/

reports/
└── *_evaluation.txt
```

---

## 17. Credits

### Dataset

COD10K dataset:

Fan, D.-P. et al., "COD10K: A Large-scale Dataset for Camouflaged Object Detection."

The project uses the CAM subset of the dataset.

### Frameworks and Libraries

- PyTorch
- TorchVision
- NumPy
- OpenCV
- Pillow
- Pandas
- Matplotlib
- Streamlit
- tqdm

---

## 18. GitHub Repository

Project repository:

https://github.com/sagarwall/camouflaged-object-detection

---

## 19. AI Declaration

AI-assisted tools were used during the development process for coding assistance, debugging, documentation support, and project organization.

The final implementation, experiments, evaluation, and project decisions were reviewed and validated by the project team.

---

## 20. License

This project is intended for academic and educational purposes.

Dataset usage is subject to the original COD10K dataset license and terms.

---

## 21. Quick Start

For a quick setup:

```bash
pip install -r requirements.txt
python src/prepare_dataset.py
python src/evaluate.py
streamlit run app.py
```

A convenience pipeline is also provided through:

```bash
bash run_all.sh
```
