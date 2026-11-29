
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from models.indisegnet import IndiSegNet
from data.dataset.idd_classes import IDD_CLASSES, NUM_CLASSES


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "IndiSegNet_Party2_Best_26.87_mIoU.pt"
)

IMAGE_SIZE = 256

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

PALETTE = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70),
    (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35),
    (0, 0, 142), (0, 0, 70), (0, 60, 100),
    (0, 80, 100), (220, 20, 60), (119, 11, 32),
    (255, 0, 0), (0, 0, 230), (0, 0, 255),
    (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 165, 0), (102, 51, 0), (153, 76, 0),
    (0, 128, 0), (135, 206, 235)
]


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    torch.set_num_threads(6)

    model = IndiSegNet(num_classes=NUM_CLASSES)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):

    resized = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    array = np.array(resized).astype(np.float32) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)

    tensor = (tensor - MEAN) / STD

    return tensor


# --------------------------------------------------
# SEGMENTATION VISUALIZATION
# --------------------------------------------------

def create_segmentation_map(prediction):

    height, width = prediction.shape

    colour_map = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    for class_id, colour in enumerate(PALETTE):
        colour_map[prediction == class_id] = colour

    return Image.fromarray(colour_map)


def create_overlay(original, segmentation):

    return Image.blend(
        original.convert("RGB"),
        segmentation.convert("RGB"),
        alpha=0.45
    )


# --------------------------------------------------
# STREAMLIT INTERFACE
# --------------------------------------------------

st.set_page_config(
    page_title="IndiSegNet Road Segmentation",
    page_icon="🚗",
    layout="wide"
)

st.title("IndiSegNet")
st.subheader("Indian Road Scene Semantic Segmentation")

st.write(
    "Upload a road-scene image to generate its "
    "26-class semantic segmentation prediction."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload a road image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    # Smaller uploaded image preview
    st.subheader("Uploaded Image")

    preview_col1, preview_col2, preview_col3 = st.columns([1, 2, 1])

    with preview_col2:
        st.image(
            original_image,
            caption="Original Road Image",
            use_container_width=True
        )

    if st.button("Generate Segmentation", type="primary"):

        try:

            with st.spinner("Loading model and processing image..."):

                model = load_model()

                input_tensor = preprocess_image(original_image)

                start_time = time.perf_counter()

                with torch.inference_mode():

                    output = model(input_tensor)

                    prediction = torch.argmax(
                        output,
                        dim=1
                    )[0].cpu().numpy()

                inference_time = time.perf_counter() - start_time

                prediction_image = Image.fromarray(
                    prediction.astype(np.uint8)
                )

                prediction_image = prediction_image.resize(
                    original_image.size,
                    Image.Resampling.NEAREST
                )

                prediction = np.array(prediction_image)

                segmentation = create_segmentation_map(prediction)

                overlay = create_overlay(
                    original_image,
                    segmentation
                )

            st.success("Segmentation completed successfully!")

            # --------------------------------------------------
            # THREE IMAGES IN ONE ROW
            # --------------------------------------------------

            st.subheader("Segmentation Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(
                    original_image,
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:
                st.image(
                    segmentation,
                    caption="Predicted Segmentation Map",
                    use_container_width=True
                )

            with col3:
                st.image(
                    overlay,
                    caption="Segmentation Overlay",
                    use_container_width=True
                )

            # --------------------------------------------------
            # INFERENCE TIME
            # --------------------------------------------------

            st.metric(
                "Model inference time",
                f"{inference_time:.4f} seconds"
            )

            st.caption(
                "CPU inference time for the forward pass; "
                "excludes image loading and preprocessing."
            )

            # --------------------------------------------------
            # DETECTED CLASSES
            # --------------------------------------------------

            st.subheader("Detected Semantic Classes")

            present_classes = np.unique(prediction)

            detected_columns = st.columns(3)

            for index, class_id in enumerate(present_classes):

                if class_id < NUM_CLASSES:

                    class_name = IDD_CLASSES[class_id]

                    with detected_columns[index % 3]:

                        st.write(
                            f"🟩 **{class_id} — {class_name}**"
                        )

            # --------------------------------------------------
            # COMPLETE CLASS COLOUR LEGEND
            # --------------------------------------------------

            st.subheader("Class Colour Legend")

            legend_columns = st.columns(3)

            for class_id in range(NUM_CLASSES):

                class_name = IDD_CLASSES[class_id]

                colour = PALETTE[class_id]

                with legend_columns[class_id % 3]:

                    st.markdown(
                        f'<span style="display:inline-block;'
                        f'width:13px;height:13px;'
                        f'background-color:rgb{colour};'
                        f'margin-right:8px;"></span>'
                        f'{class_id}: {class_name}',
                        unsafe_allow_html=True
                    )

        except Exception as error:

            st.error(f"Application error: {error}")


else:

    st.info("Upload a road image to get started.")
