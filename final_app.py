
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
import torch
from PIL import Image, ImageDraw

from models.indisegnet import IndiSegNet
from data.dataset.idd_classes import IDD_CLASSES, NUM_CLASSES


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "IndiSegNet_Party2_Best_26.87_mIoU.pt"
)

POTHOLE_MODEL_PATH = (
    CHECKPOINT_DIR / "pothole_detection.onnx"
)

IMAGE_SIZE = 256
POTHOLE_IMAGE_SIZE = 640

CONFIDENCE_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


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


# ==================================================
# LOAD INDisegNET MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"IndiSegNet checkpoint not found: {CHECKPOINT_PATH}"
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


# ==================================================
# LOAD POTHOLE DETECTION MODEL
# ==================================================

@st.cache_resource
def load_pothole_model():

    if not POTHOLE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Pothole ONNX model not found: {POTHOLE_MODEL_PATH}"
        )

    session = ort.InferenceSession(
        str(POTHOLE_MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    return session, input_name


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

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


# ==================================================
# SEMANTIC SEGMENTATION VISUALIZATION
# ==================================================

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


# ==================================================
# POTHOLE DETECTION
# ==================================================

def detect_potholes(image, session, input_name):

    # Convert original image to RGB numpy array
    original_array = np.array(image.convert("RGB"))

    height, width = original_array.shape[:2]

    # Resize using the same preprocessing approach
    # as the initial pothole testing script
    resized = cv2.resize(
        original_array,
        (POTHOLE_IMAGE_SIZE, POTHOLE_IMAGE_SIZE)
    )

    input_tensor = resized.astype(np.float32) / 255.0

    input_tensor = np.transpose(
        input_tensor,
        (2, 0, 1)
    )

    input_tensor = np.expand_dims(
        input_tensor,
        axis=0
    )

    # ONNX inference
    outputs = session.run(
        None,
        {input_name: input_tensor}
    )

    predictions = outputs[0][0].T

    boxes = []
    scores = []

    # Extract bounding boxes
    for prediction in predictions:

        x_center, y_center, box_width, box_height, confidence = prediction

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        x1 = int(
            (x_center - box_width / 2)
            * width / POTHOLE_IMAGE_SIZE
        )

        y1 = int(
            (y_center - box_height / 2)
            * height / POTHOLE_IMAGE_SIZE
        )

        x2 = int(
            (x_center + box_width / 2)
            * width / POTHOLE_IMAGE_SIZE
        )

        y2 = int(
            (y_center + box_height / 2)
            * height / POTHOLE_IMAGE_SIZE
        )

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([
            x1,
            y1,
            x2 - x1,
            y2 - y1
        ])

        scores.append(float(confidence))

    # Non-maximum suppression
    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        CONFIDENCE_THRESHOLD,
        NMS_THRESHOLD
    )

    if len(indices) == 0:
        return []

    detected = []

    for index in np.array(indices).flatten():

        x, y, box_width, box_height = boxes[index]

        detected.append({
            "box": (
                x,
                y,
                x + box_width,
                y + box_height
            ),
            "confidence": scores[index]
        })

    return detected


# ==================================================
# COMBINED RESULT
# ==================================================

def create_integrated_result(overlay, detections):

    result = overlay.convert("RGB").copy()

    draw = ImageDraw.Draw(result)

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]
        confidence = detection["confidence"]

        label = f"Pothole {confidence:.2f}"

        # Red bounding box
        draw.rectangle(
            [x1, y1, x2, y2],
            outline=(255, 40, 40),
            width=4
        )

        # Label background
        text_bbox = draw.textbbox(
            (x1, max(0, y1 - 24)),
            label
        )

        draw.rectangle(
            text_bbox,
            fill=(190, 20, 20)
        )

        draw.text(
            (x1, max(0, y1 - 24)),
            label,
            fill=(255, 255, 255)
        )

    return result


# ==================================================
# CLASS DISTRIBUTION
# ==================================================

def calculate_class_percentages(prediction):

    total_pixels = prediction.size

    class_counts = np.bincount(
        prediction.flatten(),
        minlength=NUM_CLASSES
    )

    percentages = {}

    for class_id in range(NUM_CLASSES):

        if class_counts[class_id] > 0:

            percentages[class_id] = (
                class_counts[class_id] / total_pixels
            ) * 100

    return percentages


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="IndiSegNet | Road Scene Analysis",
    page_icon="🚗",
    layout="wide"
)

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.main-title {
    font-size: 2.5rem;
    font-weight: 750;
    letter-spacing: -1px;
    margin-bottom: 0;
}

.subtitle {
    color: #8b95a5;
    font-size: 1rem;
    margin-top: 4px;
}

.section-heading {
    font-size: 1.35rem;
    font-weight: 650;
    margin-top: 1.5rem;
    margin-bottom: 0.8rem;
}

.legend-item {
    display: flex;
    align-items: center;
    gap: 9px;
    margin-bottom: 9px;
    font-size: 14px;
}

.legend-colour {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    display: inline-block;
    flex-shrink: 0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# APPLICATION HEADER
# ==================================================

st.markdown(
    '<div class="main-title">IndiSegNet</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Indian Road Scene Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Analyse road scenes through semantic segmentation "
    "and integrated pothole detection."
)

st.divider()


# ==================================================
# IMAGE UPLOAD
# ==================================================

st.markdown(
    '<div class="section-heading">Upload Road Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a road-scene image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG or PNG image."
)


if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    preview_col1, preview_col2, preview_col3 = st.columns([1, 2, 1])

    with preview_col2:

        st.image(
            original_image,
            caption="Uploaded Road Image",
            use_container_width=True
        )

    st.write("")

    analyse_button = st.button(
        "Analyse Road Scene",
        type="primary",
        use_container_width=True
    )

    if analyse_button:

        try:

            # --------------------------------------------------
            # LOAD BOTH MODELS
            # --------------------------------------------------

            with st.spinner("Loading AI models..."):

                model = load_model()

                pothole_session, pothole_input_name = (
                    load_pothole_model()
                )

            # --------------------------------------------------
            # SEGMENTATION
            # --------------------------------------------------

            with st.spinner("Performing semantic segmentation..."):

                input_tensor = preprocess_image(original_image)

                segmentation_start = time.perf_counter()

                with torch.inference_mode():

                    output = model(input_tensor)

                    prediction = torch.argmax(
                        output,
                        dim=1
                    )[0].cpu().numpy()

                segmentation_time = (
                    time.perf_counter() - segmentation_start
                )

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

            # --------------------------------------------------
            # POTHOLE DETECTION
            # --------------------------------------------------

            with st.spinner("Analysing potholes..."):

                pothole_start = time.perf_counter()

                detections = detect_potholes(
                    original_image,
                    pothole_session,
                    pothole_input_name
                )

                pothole_time = (
                    time.perf_counter() - pothole_start
                )

                integrated_result = create_integrated_result(
                    overlay,
                    detections
                )

            # --------------------------------------------------
            # ANALYSIS RESULTS
            # --------------------------------------------------

            st.success("Road scene analysis completed!")

            st.markdown(
                '<div class="section-heading">Analysis Results</div>',
                unsafe_allow_html=True
            )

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
                    caption="Segmentation Mask",
                    use_container_width=True
                )

            with col3:

                st.image(
                    integrated_result,
                    caption="Integrated Analysis Result",
                    use_container_width=True
                )

            # --------------------------------------------------
            # POTHOLE DETECTION SUMMARY
            # --------------------------------------------------

            st.markdown(
                '<div class="section-heading">'
                'Pothole Detection'
                '</div>',
                unsafe_allow_html=True
            )

            pothole_col1, pothole_col2 = st.columns(2)

            with pothole_col1:

                if detections:

                    st.error(
                        f"Potholes detected: {len(detections)}"
                    )

                    for index, detection in enumerate(detections):

                        st.write(
                            f"Pothole {index + 1}: "
                            f"{detection['confidence'] * 100:.1f}% confidence"
                        )

                else:

                    st.success("No potholes detected.")

                    st.caption(
                        "No potholes were identified above the "
                        "configured confidence threshold."
                    )

            with pothole_col2:

                st.metric(
                    "Detected potholes",
                    len(detections)
                )

            # --------------------------------------------------
            # PERFORMANCE METRICS
            # --------------------------------------------------

            st.markdown(
                '<div class="section-heading">'
                'Processing Performance'
                '</div>',
                unsafe_allow_html=True
            )

            metric1, metric2 = st.columns(2)

            with metric1:

                st.metric(
                    "Segmentation inference",
                    f"{segmentation_time:.4f} sec"
                )

            with metric2:

                st.metric(
                    "Pothole detection",
                    f"{pothole_time:.4f} sec"
                )

            st.caption(
                "Times measure model inference and detection "
                "post-processing, excluding model loading."
            )

            # --------------------------------------------------
            # CLASS DISTRIBUTION: COLOUR BARS + PIE CHART
            # --------------------------------------------------

            st.markdown(
                '<div class="section-heading">'
                'Detected Classes & Class Distribution'
                '</div>',
                unsafe_allow_html=True
            )

            percentages = calculate_class_percentages(prediction)

            sorted_classes = sorted(
                percentages.items(),
                key=lambda item: item[1],
                reverse=True
            )

            # Build chart values using the exact segmentation palette.
            chart_values = []

            for class_id, percentage in sorted_classes:

                class_name = str(IDD_CLASSES[class_id])
                colour = PALETTE[class_id]

                colour_hex = "#{:02x}{:02x}{:02x}".format(*colour)

                chart_values.append({
                    "class_name": class_name,
                    "percentage": float(percentage),
                    "colour": colour_hex
                })

            distribution_col, pie_col = st.columns([1.15, 1])

            # LEFT: class coverage bars
            with distribution_col:

                st.markdown("#### Class Coverage")

                for class_id, percentage in sorted_classes:

                    class_name = str(IDD_CLASSES[class_id])
                    colour = PALETTE[class_id]
                    colour_hex = "#{:02x}{:02x}{:02x}".format(*colour)

                    st.markdown(
                        f"""
                        <div style="margin-bottom: 14px;">
                            <div style="
                                display: flex;
                                justify-content: space-between;
                                align-items: center;
                                gap: 12px;
                                margin-bottom: 5px;
                                font-size: 0.9rem;
                            ">
                                <span style="display:flex;align-items:center;gap:8px;">
                                    <span style="
                                        width:10px;
                                        height:10px;
                                        border-radius:3px;
                                        background:{colour_hex};
                                        display:inline-block;
                                        flex-shrink:0;
                                    "></span>
                                    <span>{class_name}</span>
                                </span>
                                <strong style="white-space:nowrap;">
                                    {percentage:.2f}%
                                </strong>
                            </div>
                            <div style="
                                width:100%;
                                height:10px;
                                background:rgba(128,128,128,0.18);
                                border-radius:20px;
                                overflow:hidden;
                            ">
                                <div style="
                                    width:{percentage:.4f}%;
                                    height:100%;
                                    background:{colour_hex};
                                    border-radius:20px;
                                "></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            # RIGHT: interactive pie chart
            with pie_col:

                st.markdown("#### Class Distribution")

                if chart_values:

                    pie_chart_spec = {
                        "data": {
                            "values": chart_values
                        },
                        "mark": {
                            "type": "arc",
                            "innerRadius": 0,
                            "outerRadius": 115,
                            "stroke": "white",
                            "strokeWidth": 1
                        },
                        "encoding": {
                            "theta": {
                                "field": "percentage",
                                "type": "quantitative"
                            },
                            "color": {
                                "field": "class_name",
                                "type": "nominal",
                                "scale": {
                                    "domain": [
                                        item["class_name"]
                                        for item in chart_values
                                    ],
                                    "range": [
                                        item["colour"]
                                        for item in chart_values
                                    ]
                                },
                                "legend": None
                            },
                            "tooltip": [
                                {
                                    "field": "class_name",
                                    "type": "nominal",
                                    "title": "Class"
                                },
                                {
                                    "field": "percentage",
                                    "type": "quantitative",
                                    "title": "Pixel coverage",
                                    "format": ".2f"
                                }
                            ]
                        },
                        "view": {
                            "stroke": None
                        }
                    }

                    st.vega_lite_chart(
                        pie_chart_spec,
                        use_container_width=True
                    )

                    st.caption(
                        "Hover over a pie segment to view its class "
                        "and pixel coverage percentage."
                    )

                else:

                    st.info("No classes were detected in this image.")

            # --------------------------------------------------
            # DETECTED CLASS COLOUR LEGEND
            # --------------------------------------------------

            st.markdown(
                '<div class="section-heading">'
                'Class Colour Legend'
                '</div>',
                unsafe_allow_html=True
            )

            legend_columns = st.columns(3)

            for class_id in range(NUM_CLASSES):

                class_name = IDD_CLASSES[class_id]

                colour = PALETTE[class_id]

                colour_hex = "#{:02x}{:02x}{:02x}".format(
                    *colour
                )

                with legend_columns[class_id % 3]:

                    st.markdown(
                        f'<div class="legend-item">'
                        f'<span class="legend-colour" '
                        f'style="background-color:{colour_hex};">'
                        f'</span>'
                        f'<span>{class_id}: {class_name}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

            st.divider()

            st.caption(
                "IndiSegNet | Intelligent Indian Road Scene Analysis"
            )

        except Exception as error:

            st.error(
                f"Application error: {error}"
            )

else:

    st.info(
        "Upload a road image to begin the analysis."
    )
