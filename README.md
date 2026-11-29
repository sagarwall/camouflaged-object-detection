# CAMO-VISION
### Camouflaged Object Detection and Segmentation Using Deep Learning

**GitHub:** https://github.com/sagarwall/camouflaged-object-detection

CAMO-VISION is a deep learning-based computer vision project for pixel-level detection and segmentation of camouflaged objects. It implements and compares three segmentation architectures: U-Net, Attention U-Net, and Boundary-Aware U-Net.

The project also includes a Streamlit application for interactive image segmentation and visualization.

---

## 1. Project Overview

Camouflaged objects are difficult to identify because their appearance, texture, and color closely resemble their surroundings.

This project approaches the problem as binary semantic segmentation. Given an input image, the model predicts a foreground mask identifying the camouflaged object.

### Key Features

- Image preprocessing and mask generation
- Pixel-level camouflaged object segmentation
- U-Net, Attention U-Net, and Boundary-Aware U-Net
- Segmentation masks and prediction visualizations
- Detection overlays and probability maps
- Boundary prediction and analysis
- Quantitative model comparison
- Streamlit-based interactive interface

## 2. Dataset

### COD10K

The project uses the camouflaged-object (CAM) subset of the COD10K dataset.

**Dataset sources:**
- Official dataset page: https://dengpingfan.github.io/pages/COD.html
- Original research paper: https://openaccess.thecvf.com/content_CVPR_2020/html/Fan_Camouflaged_Object_Detection_CVPR_2020_paper.html

Only camouflaged images are included in the experiments. Non-camouflaged images are excluded.

### Dataset Statistics

| Split | Number of images |
|---|---:|
| Original CAM training subset | 3,040 |
| Training after validation split | 2,736 |
| Validation | 304 |
| CAM test subset | 2,026 |

The training subset is divided into training and validation sets using a 90:10 split and random seed 42. The test subset is kept separate for evaluation.

### Expected Dataset Structure

Download and extract COD10K-v3 inside `data/raw/`:

```text
data/raw/COD10K-v3/
    Train/
        Image/
        GT_Object/
        GT_Edge/
    Test/
        Image/
        GT_Object/
        GT_Edge/
```

The dataset is not included in this GitHub repository.

## 3. Preprocessing

The preprocessing pipeline performs the following operations:

1. Selects camouflaged (CAM) samples.
2. Matches input images with their object masks and edge annotations.
3. Resizes images and masks to 256 × 256 pixels.
4. Converts images and masks into tensors.
5. Generates CSV manifests for training and testing.

Run preprocessing using:

```bash
python src/prepare_dataset.py
```

The generated manifests are stored in `data/processed/`.

## 4. Model Architectures

Three segmentation architectures are implemented.

### 4.1 U-Net

U-Net is the baseline encoder-decoder segmentation architecture. Skip connections transfer spatial information from the encoder to the decoder.

**Parameters:** 7,765,985

### 4.2 Attention U-Net

Attention U-Net introduces attention gates to help the network focus on relevant image regions and suppress less useful background information.

**Parameters:** 7,854,717

### 4.3 Boundary-Aware U-Net

Boundary-Aware U-Net extends the segmentation architecture with an additional boundary prediction branch. It produces both a segmentation prediction and a boundary prediction.

**Parameters:** 7,854,750

## 5. Training Configuration

The experiments use the following common settings:

| Configuration | Value |
|---|---|
| Input resolution | 256 × 256 |
| Batch size | 4 |
| Validation ratio | 10% |
| Random seed | 42 |
| Optimizer | Adam |
| Baseline loss | Binary Cross-Entropy + Dice Loss |

The Boundary-Aware U-Net additionally uses a boundary loss component.

The individual training scripts contain model-specific epoch and learning-rate settings. Refer to the corresponding scripts for the exact configurations:

- `src/train_model.py`
- `src/train_attention.py`
- `src/train_boundary.py`

## 6. Experimental Results

All three architectures were evaluated on the 2,026-image COD10K CAM test subset.

### Quantitative Comparison

| Metric | U-Net | Attention U-Net | Boundary-Aware U-Net |
|---|---:|---:|---:|
| Dice | **0.4231** | 0.4114 | 0.3453 |
| IoU | **0.2683** | 0.2589 | 0.2087 |
| Precision | **0.4073** | 0.3973 | 0.3038 |
| Recall | **0.4402** | 0.4265 | 0.3998 |
| F1-score | **0.4231** | 0.4114 | 0.3453 |
| Accuracy | **0.8913** | 0.8895 | 0.8627 |

### Results Analysis

U-Net achieved the best overall performance among the three evaluated architectures on the reported metrics.

Attention U-Net achieved slightly lower segmentation scores than the baseline. Boundary-Aware U-Net also underperformed in the current experiments, with a boundary Dice score of 0.0000.

These results indicate that adding attention or an auxiliary boundary branch did not improve performance under the current experimental settings.

The results are reported as obtained; no performance improvement is assumed where the experiments did not demonstrate one.

## 7. Results and Visualizations

Evaluation reports and prediction images are organized under the `results/` directory.

```text
results/
    reports/
        unet_evaluation.txt
        attention_unet_evaluation.txt
        boundary_aware_evaluation.txt
        boundary_aware_training.txt
        model_comparison.csv

    predictions/
        unet/
        boundary_aware/
```

The prediction folders contain sample visualizations, including original images, predicted masks, and boundary outputs where applicable.

## 8. Project Structure

```text
computer vision project/
    app.py
    README.md
    requirements.txt
    run_all.sh

    src/
        dataset.py
        prepare_dataset.py
        unet.py
        attention_unet.py
        boundary_aware_unet.py
        train_model.py
        train_attention.py
        train_boundary.py
        evaluate.py
        evaluate_attention.py
        evaluate_boundary.py

    data/
        raw/
        processed/

    checkpoints/

    results/
        reports/
        predictions/
```

Dataset files, virtual environments, and model checkpoints are excluded from the public Git repository.

## 9. Installation and Setup

### Requirements

- Python 3.11
- PyTorch
- TorchVision
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Pillow
- tqdm
- Streamlit

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Dataset Setup

Download COD10K-v3 from the dataset source and place it at:

```text
data/raw/COD10K-v3/
```

Ensure that the `Train` and `Test` directories contain the expected image, object-mask, and edge-mask folders.

### Checkpoint Setup

The trained model checkpoint files are not stored in the public Git repository because of their size.

Obtain `checkpoints_bundle.zip` from the accompanying project submission package. Extract the three checkpoint files into:

```text
checkpoints/
    unet_best.pth
    attention_unet_best.pth
    boundary_aware_best.pth
```

The evaluation pipeline requires these trained checkpoints.

## 10. Running the Evaluation Pipeline

After installing dependencies and placing the dataset and checkpoints in their expected locations, run:

```bash
bash run_all.sh
```

The script performs the following steps:

1. Checks whether the dataset is available.
2. Checks whether all three model checkpoints are available.
3. Generates the dataset manifests.
4. Evaluates U-Net.
5. Evaluates Attention U-Net.
6. Evaluates Boundary-Aware U-Net.

Evaluation reports are saved under `results/reports/`, and prediction visualizations are saved under `results/predictions/`.

**Note:** The script requires Bash. On Windows, run it using Git Bash or WSL. The dataset and checkpoint setup must be completed before running the script.

Individual evaluation scripts can also be executed separately:

```bash
python src/evaluate.py
python src/evaluate_attention.py
python src/evaluate_boundary.py
```

## 11. Running the Streamlit Application

Start the interactive application using:

```bash
streamlit run app.py
```

The application provides an interface for uploading an image, selecting a segmentation model, and viewing the generated segmentation outputs.

## 12. Hardware and Runtime

The project was developed and tested using the following environments:

**Local development environment**
- Operating System: Windows
- Python: 3.11
- CPU: Intel-based laptop CPU
- GPU: Intel Iris Xe integrated graphics
- RAM: 16 GB
- Local training: CPU

**Additional training environment**
- Platform: Google Colab
- GPU: NVIDIA Tesla T4

Runtime varies depending on the model, hardware, and number of epochs. No single runtime estimate is claimed for all environments.

## 13. Limitations

- Camouflaged objects can be difficult to segment because their appearance closely resembles the background.
- Local CPU training is computationally expensive.
- Attention U-Net did not outperform the baseline U-Net in the current experiments.
- Boundary-Aware U-Net did not improve the reported segmentation metrics.
- The boundary prediction branch requires further investigation and improved supervision.
- The current implementation focuses on image-based segmentation rather than real-time video processing.

## 14. Future Work

Potential improvements include:

- Training with longer schedules and stronger GPU resources.
- Improved data augmentation.
- Multi-scale feature extraction.
- Better boundary supervision.
- Transformer-based segmentation architectures.
- Improved post-processing techniques.
- Extension to video-based camouflaged object detection.

## 15. Credits and References

### Dataset

Fan, D.-P., Ji, G.-P., Sun, G., Cheng, M.-M., Shen, J., and Shao, L.  
"Camouflaged Object Detection."  
Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020.

Dataset page: https://dengpingfan.github.io/pages/COD.html

### Frameworks and Libraries

- PyTorch
- TorchVision
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Pillow
- Streamlit
- tqdm

The COD10K dataset remains subject to its original authors' usage terms. Please consult the official dataset source before redistribution or commercial use.

## 16. GitHub Repository

**Project repository:**  
https://github.com/sagarwall/camouflaged-object-detection

The repository contains the implementation, training and evaluation scripts, application code, documentation, and selected experiment results.

## 17. AI Declaration

AI-assisted tools were used during development for coding assistance, debugging, documentation support, and project organization.

The project team reviewed the implementation, experiments, evaluation outputs, and final project decisions. AI assistance is acknowledged as part of the development process.

## 18. License and Usage

This project is intended for academic and educational use.

The project code and the COD10K dataset may be subject to different usage terms. Dataset usage and redistribution must follow the original dataset terms.