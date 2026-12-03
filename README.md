# IndiSegNet – Intelligent Indian Road Scene Segmentation & Pothole Detection

An integrated deep-learning application for Indian road-scene understanding, combining **26-class semantic segmentation** with **pothole detection** in a unified Streamlit interface.

The system uses an IndiSegNet-inspired segmentation architecture and a pothole detection model to analyse uploaded road images and present their results together.

## 1. Project Overview

Indian road environments contain complex traffic conditions, diverse road users, irregular road surfaces and challenging visual scenarios.

This project aims to improve road-scene understanding through two complementary computer vision tasks:

- **Semantic Segmentation:** Identifies and classifies 26 categories of road-scene elements at pixel level.
- **Pothole Detection:** Detects potholes and marks their locations using bounding boxes.

## 2. Key Features

- 26-class semantic segmentation of Indian road scenes.
- Integrated pothole detection.
- Single-image upload and unified analysis workflow.
- Original image, segmentation mask and integrated result.
- Pothole bounding boxes and confidence information.
- Detected semantic classes and their pixel distribution.
- Complete colour legend for all 26 segmentation classes.
- Inference-time information.
- Interactive Streamlit interface.

## 3. System Architecture

The application combines two independent models:

### A. IndiSegNet – Semantic Segmentation

The segmentation network follows an IndiSegNet-inspired architecture consisting of:

1. **ResNet50 Backbone:** Extracts visual features from the input image.
2. **Multi-Scale Context Feature (MSCF):** Captures contextual information at multiple scales.
3. **Edge Feature Refinement (EFR):** Refines features to improve edge and boundary representation.
4. **Segmentation Head:** Generates pixel-level predictions for 26 semantic classes.

Input: 256 × 256 RGB image  
Output: 26-channel segmentation logits

### B. Pothole Detection

A separate pothole detection model analyses the original road image and identifies potential potholes.

Its output includes:

- Pothole bounding boxes.
- Detection confidence scores.
- Number of detected potholes.

### C. Integrated Application Workflow

1. User uploads a road image.
2. IndiSegNet generates the semantic segmentation.
3. The pothole detection model independently analyses the original image.
4. Both outputs are combined into an integrated visual result.
5. The application displays the analysis results.

The segmentation output is not used as the pothole detector's input. Both models analyse the original image independently.

## 4. Application Output

The application presents three main visual outputs:

| Output            | Description                                               |
| ----------------- | --------------------------------------------------------- |
| Original Image    | Uploaded road-scene image                                 |
| Segmentation Mask | Pixel-level classification of 26 classes                  |
| Integrated Result | Segmentation overlay with detected pothole bounding boxes |

Additional information includes detected classes, class-wise pixel distribution, pothole count, confidence information and a complete class-colour legend.

## 5. Segmentation Model Evaluation

The selected Party 2 checkpoint recorded the following validation results:

| Metric            | Validation Result |
| ----------------- | ----------------: |
| mIoU              |            26.87% |
| Mean Dice         |            35.83% |
| Pixel Accuracy    |            76.94% |
| Validation Loss   |            0.7375 |
| Number of Classes |                26 |

These values represent the recorded validation results from the original model evaluation, not independent test-set performance.

## 6. Robustness Evaluation

The segmentation model was evaluated on a fixed 100-image validation subset under clean and simulated corrupted conditions.

| Condition      |   mIoU |
| -------------- | -----: |
| Clean Images   | 26.16% |
| Gaussian Noise | 11.09% |
| Blur           | 16.72% |
| Synthetic Rain | 25.69% |
| Occlusion      | 23.95% |

The model showed greater sensitivity to Gaussian noise and blur. These results apply to the specific synthetic transformations used in the experiment.

## 7. Technologies Used

- Python
- PyTorch
- Torchvision
- ONNX Runtime
- OpenCV
- NumPy
- Pillow
- Streamlit
- Matplotlib

## 8. Repository Structure

```text
IndiSegNet/
│
├── data/
│   └── dataset/
│
├── models/
│   ├── resnet_backbone.py
│   ├── mscf.py
│   ├── efr.py
│   └── indisegnet.py
│
├── checkpoints/              # Download separately
│   ├── IndiSegNet_Party2_Best_26.87_mIoU.pt
│   └── pothole_detection.onnx
│
├── final_app.py
├── config.py
├── metrics.py
├── evaluate_party2.py
├── robustness_party2.py
├── inference_one.py
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset and trained model files are distributed separately and are not included in the source repository.

## 9. Installation and Setup

### Requirements

- Python 3.10 or a compatible Python version
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/TulasiShetty1806/IndiSegNet.git
cd IndiSegNet
```

### Step 2: Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

If PyTorch installation fails, install a compatible PyTorch and Torchvision combination using the official PyTorch installation instructions.

### Step 4: Download the Trained Models

Visit the project's GitHub Releases page:

https://github.com/TulasiShetty1806/IndiSegNet/releases

Download both model files:

- `IndiSegNet_Party2_Best_26.87_mIoU.pt`
- `pothole_detection.onnx`

Create a folder named `checkpoints` in the project root and place both downloaded files inside it.

The final structure should be:

```text
checkpoints/
├── IndiSegNet_Party2_Best_26.87_mIoU.pt
└── pothole_detection.onnx
```

Both filenames and their locations must match exactly.

### Step 5: Run the Application

From the project root:

```bash
streamlit run final_app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Upload a road-scene image to begin the analysis.

## 10. Dataset

This project uses the **India Driving Dataset (IDD)**, designed to represent challenging Indian road and traffic scenarios.

Dataset source: https://idd.insaan.iiit.ac.in/

The dataset is not included in this repository because of its size and distribution considerations.

## 12. Research References

- Varma et al., _IDD: A Dataset for Exploring Problems of Autonomous Navigation in Unstructured Environments_, WACV 2019.
- IndiSegNet-inspired architecture and related research implementations.

---

**Project:** IndiSegNet – Intelligent Indian Road Scene Segmentation & Pothole Detection  
**Application:** Integrated Dual-Model Computer Vision System  
**Primary Tasks:** Semantic Image Segmentation and Pothole Detection  
**Interface:** Streamlit
