import os
import sys
import io

import numpy as np
import streamlit as st
import torch
from PIL import Image


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")

if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)


# =========================================================
# MODEL IMPORTS
# =========================================================

from unet import UNet
from attention_unet import AttentionUNet
from boundary_aware_unet import BoundaryAwareUNet


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="CAMO-VISION",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# DARK NAVY + RED THEME
# =========================================================

st.markdown(
    """
    <style>

    /* ==========================================
       MAIN APP
       ========================================== */

    .stApp {
        background: #07182b;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }


    /* ==========================================
       HEADINGS
       ========================================== */

    h1,
    h2,
    h3,
    h4 {
        color: #f4ead7 !important;
    }

    .stMarkdown p {
        color: #c9c1b5;
    }

    [data-testid="stCaptionContainer"] {
        color: #a89f95 !important;
    }


    /* ==========================================
       SIDEBAR
       ========================================== */

    section[data-testid="stSidebar"] {
        background: #061526 !important;
        border-right: 1px solid #3b1b22 !important;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label {
        color: #f4ead7 !important;
    }


    /* ==========================================
       MODEL SELECTBOX
       ========================================== */

    div[data-baseweb="select"] > div {
        background: #3b1118 !important;
        border: 1px solid #8f2635 !important;
        border-radius: 10px !important;
        min-height: 44px !important;
    }

    div[data-baseweb="select"] span {
        color: #ff6b6b !important;
        font-weight: 900 !important;
    }

    div[data-baseweb="select"] svg {
        fill: #ff6b6b !important;
    }

    div[role="listbox"] {
        background: #220c11 !important;
        border: 1px solid #8f2635 !important;
    }

    div[role="option"] {
        background: #220c11 !important;
        color: #f4ead7 !important;
    }

    div[role="option"] span {
        color: #f4ead7 !important;
        font-weight: 700 !important;
    }

    div[role="option"]:hover {
        background: #5b1823 !important;
    }

    div[role="option"]:hover span {
        color: #ff6b6b !important;
    }


    /* ==========================================
       MAIN CARDS
       ========================================== */

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #0c2139 !important;
        border: 1px solid #3b1b22 !important;
        border-radius: 16px !important;
    }


    /* ==========================================
       ALERT / SELECTED MODEL
       ========================================== */

    div[data-testid="stAlert"] {
        background: #3b1118 !important;
        border: 1px solid #8f2635 !important;
        color: #f4ead7 !important;
    }

    div[data-testid="stAlert"] p {
        color: #f4ead7 !important;
        font-weight: 800 !important;
    }


    /* ==========================================
       FILE UPLOADER
       ========================================== */

    div[data-testid="stFileUploader"] {
        background: #f4ead7 !important;
        border-radius: 13px !important;
        padding: 8px !important;
    }

    div[data-testid="stFileUploader"] section {
        background: transparent !important;
        border: 2px dashed #8f2635 !important;
    }

    div[data-testid="stFileUploader"] * {
        color: #07182b !important;
    }


    /* ==========================================
       RUN DETECTION BUTTON
       ========================================== */

    div.stButton > button {
        background: #8f2635 !important;
        color: #ffffff !important;
        border: 1px solid #b83a4b !important;
        border-radius: 10px !important;
        min-height: 50px !important;
        font-weight: 900 !important;
        letter-spacing: 1px !important;
    }

    div.stButton > button:hover {
        background: #b83a4b !important;
        color: #ffffff !important;
    }


    /* ==========================================
       SUCCESS MESSAGE
       ========================================== */

    div[data-testid="stAlert"] p {
        color: #f4ead7 !important;
        font-weight: 800 !important;
    }


    /* ==========================================
       METRIC CARDS
       ========================================== */

    div[data-testid="stMetric"] {
        background: #3b1118 !important;
        border: 1px solid #8f2635 !important;
        border-radius: 13px !important;
        padding: 15px !important;
    }

    div[data-testid="stMetric"] label {
        color: #d89a9a !important;
        font-weight: 800 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffb3b3 !important;
        font-weight: 900 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #f4ead7 !important;
    }


    /* ==========================================
       DOWNLOAD BUTTONS
       ========================================== */

    div[data-testid="stDownloadButton"] button {
        background: #220c11 !important;
        color: #f4ead7 !important;
        border: 1px solid #8f2635 !important;
        border-radius: 9px !important;
    }

    div[data-testid="stDownloadButton"] button:hover {
        background: #5b1823 !important;
        color: #ffffff !important;
        border-color: #b83a4b !important;
    }


    /* ==========================================
       DIVIDERS
       ========================================== */

    hr {
        border-color: #3b1b22 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model(model_name):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if model_name == "U-Net":

        model = UNet()

        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            "unet_best.pth"
        )

    elif model_name == "Attention U-Net":

        model = AttentionUNet()

        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            "attention_unet_best.pth"
        )

    else:

        model = BoundaryAwareUNet()

        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            "boundary_aware_best.pth"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model, device


# =========================================================
# PREPROCESS IMAGE
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    resized = image.resize(
        (256, 256),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        resized
    ).astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        array
    ).permute(2, 0, 1)

    tensor = tensor.unsqueeze(0)

    return resized, tensor


# =========================================================
# PREDICTION
# =========================================================

def predict(
    model,
    device,
    tensor,
    model_name
):

    tensor = tensor.to(device)

    with torch.no_grad():

        output = model(tensor)

        if model_name == "Boundary-Aware U-Net":

            segmentation = output[0]
            boundary_output = output[1]

            probability = torch.sigmoid(
                segmentation
            )

            boundary_probability = torch.sigmoid(
                boundary_output
            )

        else:

            probability = torch.sigmoid(
                output
            )

            boundary_probability = None

    probability = (
        probability
        .squeeze()
        .cpu()
        .numpy()
    )

    mask = (
        probability >= 0.5
    ).astype(np.uint8)

    boundary_probability_array = None

    if boundary_probability is not None:

        boundary_probability_array = (
            boundary_probability
            .squeeze()
            .cpu()
            .numpy()
        )

    return (
        probability,
        mask,
        boundary_probability_array
    )


# =========================================================
# EXTRACT BOUNDARY FROM SEGMENTATION
# =========================================================

def extract_boundary(mask):

    boundary = np.zeros_like(mask)

    boundary[:-1, :] |= (
        mask[:-1, :] != mask[1:, :]
    )

    boundary[:, :-1] |= (
        mask[:, :-1] != mask[:, 1:]
    )

    return boundary.astype(np.uint8)


# =========================================================
# CREATE DETECTION OVERLAY
# =========================================================

def create_overlay(
    image,
    mask
):

    base = np.asarray(
        image.convert("RGB")
    ).copy()

    overlay = base.copy()

    # Red object highlight
    overlay[mask == 1] = [
        210,
        45,
        60
    ]

    result = (
        0.55 * base +
        0.45 * overlay
    ).astype(np.uint8)

    return Image.fromarray(result)


# =========================================================
# CREATE BOUNDARY OVERLAY
# =========================================================

def create_boundary_overlay(
    image,
    boundary
):

    base = np.asarray(
        image.convert("RGB")
    ).copy()

    base[boundary == 1] = [
        255,
        60,
        60
    ]

    return Image.fromarray(base)


# =========================================================
# IMAGE TO BYTES
# =========================================================

def image_to_bytes(image):

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        "# CAMO-VISION"
    )

    st.caption(
        "Deep Learning · Segmentation"
    )

    st.divider()

    st.markdown(
        "### DETECTION MODEL"
    )

    model_name = st.selectbox(
        "Select Detection Model",
        [
            "U-Net",
            "Attention U-Net",
            "Boundary-Aware U-Net"
        ],
        label_visibility="collapsed"
    )

    st.markdown(
        "### SYSTEM"
    )

    device_name = (
        "CUDA / GPU"
        if torch.cuda.is_available()
        else "CPU"
    )

    st.markdown(
        f"""
        **DEVICE**

        {device_name}

        ---

        **INPUT**

        256 × 256

        ---

        **DATASET**

        COD10K

        ---

        **TASK**

        SEGMENTATION
        """
    )


# =========================================================
# HERO
# =========================================================

st.markdown(
    "# See what is **hidden.**"
)

st.caption(
    "Upload an image and use a trained deep learning model "
    "to identify camouflaged objects through pixel-level segmentation."
)

st.divider()


# =========================================================
# DETECTION WORKSPACE
# =========================================================

st.markdown(
    "## Detection Workspace"
)

st.caption(
    "Choose a model, upload an image, and run segmentation."
)

left, right = st.columns(
    2,
    gap="large"
)


# =========================================================
# INPUT IMAGE
# =========================================================

with left:

    with st.container(border=True):

        st.subheader(
            "📤 Input Image"
        )

        st.caption(
            "Upload a JPG, JPEG, or PNG image."
        )

        uploaded_file = st.file_uploader(
            "Upload image",
            type=[
                "jpg",
                "jpeg",
                "png"
            ],
            label_visibility="collapsed"
        )


# =========================================================
# SELECTED MODEL
# =========================================================

with right:

    with st.container(border=True):

        st.subheader(
            "🧠 Selected Model"
        )

        st.caption(
            "Trained model selected for segmentation."
        )

        st.info(
            model_name
        )


# =========================================================
# RUN BUTTON
# =========================================================

st.write("")

run_detection = st.button(
    "▶  RUN DETECTION",
    use_container_width=True
)


# =========================================================
# RUN DETECTION
# =========================================================

if run_detection:

    if uploaded_file is None:

        st.warning(
            "Please upload an image first."
        )

    else:

        with st.spinner(
            f"Running {model_name}..."
        ):

            try:

                model, device = load_model(
                    model_name
                )

                original = Image.open(
                    uploaded_file
                ).convert("RGB")

                resized, tensor = preprocess_image(
                    original
                )

                (
                    probability,
                    mask,
                    boundary_probability
                ) = predict(
                    model,
                    device,
                    tensor,
                    model_name
                )

                overlay = create_overlay(
                    resized,
                    mask
                )

                detected_boundary = extract_boundary(
                    mask
                )

                boundary_overlay = (
                    create_boundary_overlay(
                        resized,
                        detected_boundary
                    )
                )

                st.session_state["result"] = {
                    "original": resized,
                    "mask": mask,
                    "probability": probability,
                    "overlay": overlay,
                    "boundary_probability":
                        boundary_probability,
                    "detected_boundary":
                        detected_boundary,
                    "boundary_overlay":
                        boundary_overlay,
                    "model":
                        model_name
                }

                st.success(
                    "Detection completed successfully."
                )

            except Exception as error:

                st.error(
                    f"Detection failed: {error}"
                )


# =========================================================
# SHOW RESULTS
# =========================================================

if "result" in st.session_state:

    result = st.session_state["result"]

    original = result["original"]
    mask = result["mask"]
    probability = result["probability"]
    overlay = result["overlay"]

    boundary_probability = (
        result["boundary_probability"]
    )

    detected_boundary = (
        result["detected_boundary"]
    )

    boundary_overlay = (
        result["boundary_overlay"]
    )

    selected_model = result["model"]


    # =====================================================
    # DETECTION RESULTS
    # =====================================================

    st.divider()

    st.markdown(
        "## Detection Results"
    )

    st.caption(
        f"Segmentation generated using {selected_model}."
    )


    # -----------------------------------------------------
    # ORIGINAL + MASK
    # -----------------------------------------------------

    col1, col2 = st.columns(
        2,
        gap="large"
    )

    with col1:

        with st.container(border=True):

            st.subheader(
                "Original Image"
            )

            st.image(
                original,
                use_container_width=True
            )

    with col2:

        with st.container(border=True):

            st.subheader(
                "Segmentation Mask"
            )

            mask_image = Image.fromarray(
                (
                    mask * 255
                ).astype(np.uint8)
            )

            st.image(
                mask_image,
                use_container_width=True
            )


    # -----------------------------------------------------
    # OVERLAY + PROBABILITY
    # -----------------------------------------------------

    col3, col4 = st.columns(
        2,
        gap="large"
    )

    with col3:

        with st.container(border=True):

            st.subheader(
                "Detection Overlay"
            )

            st.image(
                overlay,
                use_container_width=True
            )

    with col4:

        with st.container(border=True):

            st.subheader(
                "Probability Map"
            )

            st.image(
                probability,
                use_container_width=True
            )


    # =====================================================
    # ANALYSIS
    # =====================================================

    st.markdown(
        "## Analysis"
    )

    detected_area = (
        np.sum(mask)
        /
        mask.size
        *
        100
    )

    mean_probability = (
        np.mean(probability)
        *
        100
    )

    m1, m2, m3, m4 = st.columns(4)

    with m1:

        st.metric(
            "MODEL",
            selected_model
        )

    with m2:

        st.metric(
            "INPUT SIZE",
            "256 × 256"
        )

    with m3:

        st.metric(
            "DETECTED AREA",
            f"{detected_area:.2f}%"
        )

    with m4:

        st.metric(
            "MEAN PROBABILITY",
            f"{mean_probability:.2f}%"
        )


    # =====================================================
    # BOUNDARY ANALYSIS
    # =====================================================

    st.divider()

    st.markdown(
        "## Boundary Analysis"
    )

    st.caption(
        "Object contours extracted from the predicted segmentation."
    )


    b1, b2 = st.columns(
        2,
        gap="large"
    )


    # -----------------------------------------------------
    # BOUNDARY OVERLAY
    # -----------------------------------------------------

    with b1:

        with st.container(border=True):

            st.subheader(
                "🔴 Detected Object Boundary"
            )

            st.image(
                boundary_overlay,
                use_container_width=True
            )

            st.caption(
                "Red contour shows the detected object boundary."
            )


    # -----------------------------------------------------
    # BOUNDARY MAP
    # -----------------------------------------------------

    with b2:

        with st.container(border=True):

            if boundary_probability is not None:

                st.subheader(
                    "Boundary Probability Map"
                )

                st.image(
                    boundary_probability,
                    use_container_width=True
                )

                st.caption(
                    "Boundary prediction produced by Boundary-Aware U-Net."
                )

            else:

                st.subheader(
                    "Boundary Map"
                )

                boundary_image = Image.fromarray(
                    (
                        detected_boundary * 255
                    ).astype(np.uint8)
                )

                st.image(
                    boundary_image,
                    use_container_width=True
                )

                st.caption(
                    "Boundary extracted from the segmentation mask."
                )


    # =====================================================
    # BOUNDARY METRICS
    # =====================================================

    boundary_pixels = int(
        np.sum(detected_boundary)
    )

    boundary_coverage = (
        boundary_pixels
        /
        detected_boundary.size
        *
        100
    )

    bm1, bm2 = st.columns(2)

    with bm1:

        st.metric(
            "BOUNDARY PIXELS",
            f"{boundary_pixels:,}"
        )

    with bm2:

        st.metric(
            "BOUNDARY COVERAGE",
            f"{boundary_coverage:.2f}%"
        )


    # =====================================================
    # EXPORT RESULTS
    # =====================================================

    st.divider()

    st.markdown(
        "## Export Results"
    )

    d1, d2, d3 = st.columns(3)

    with d1:

        st.download_button(
            "↓ Download Segmentation Mask",
            data=image_to_bytes(
                mask_image
            ),
            file_name="segmentation_mask.png",
            mime="image/png",
            use_container_width=True
        )

    with d2:

        st.download_button(
            "↓ Download Detection Overlay",
            data=image_to_bytes(
                overlay
            ),
            file_name="detection_overlay.png",
            mime="image/png",
            use_container_width=True
        )

    with d3:

        boundary_image = Image.fromarray(
            (
                detected_boundary * 255
            ).astype(np.uint8)
        )

        st.download_button(
            "↓ Download Boundary Map",
            data=image_to_bytes(
                boundary_image
            ),
            file_name="boundary_map.png",
            mime="image/png",
            use_container_width=True
        )


# =========================================================
# ABOUT
# =========================================================

st.divider()

st.markdown(
    "## About CAMO-VISION"
)

st.caption(
    "Deep learning based camouflaged object segmentation."
)

a1, a2, a3 = st.columns(3)


with a1:

    with st.container(border=True):

        st.subheader(
            "👁️ Camouflaged Objects"
        )

        st.write(
            "Camouflaged objects have visual characteristics "
            "similar to their surroundings, making them difficult "
            "to identify."
        )


with a2:

    with st.container(border=True):

        st.subheader(
            "🧠 Deep Learning"
        )

        st.write(
            "Encoder-decoder segmentation networks are used "
            "to predict object regions at pixel level."
        )


with a3:

    with st.container(border=True):

        st.subheader(
            "🎯 COD10K"
        )

        st.write(
            "The project uses the CAM subset of the COD10K "
            "dataset for camouflaged object segmentation."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "CAMO-VISION  •  COMPUTER VISION PROJECT  •  COD10K"
)