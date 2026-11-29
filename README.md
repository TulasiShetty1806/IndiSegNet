# IndiSegNet – Indian Road Scene Segmentation

A deep-learning-based semantic image segmentation project designed to identify and classify different elements in Indian road scenes.

IndiSegNet uses a ResNet50-based architecture with Multi-Scale Context Feature (MSCF) and Edge Feature Refinement (EFR) modules to generate pixel-level segmentation maps.

## Project Overview

The project focuses on semantic segmentation of Indian road environments using the India Driving Dataset (IDD).

Given an input road-scene image, the model predicts the semantic category of each pixel and generates a color-coded segmentation map.

**Key Features**
- Semantic segmentation of Indian road scenes.
- ResNet50 feature extraction backbone.
- Multi-Scale Context Feature (MSCF) module.
- Edge Feature Refinement (EFR) module.
- 26 semantic classes.
- Image segmentation visualization through a Streamlit web application.
- Original image, segmentation map and overlay visualization.

## Model Architecture

The IndiSegNet architecture consists of four main components:

1. **ResNet50 Backbone:** Extracts visual features from the input image.
2. **MSCF Module:** Captures contextual information at multiple scales.
3. **EFR Module:** Refines feature representations with attention to edge information.
4. **Segmentation Head:** Generates pixel-wise predictions for 26 semantic classes.

**Input:** RGB road-scene image resized to 256 × 256 pixels.

**Output:** Pixel-level semantic segmentation with 26 classes.

## Dataset

The project uses the **India Driving Dataset (IDD)**, which contains diverse road scenes captured in Indian traffic environments.

Dataset website: https://idd.insaan.iiit.ac.in/

The dataset is not included in this repository because of its size.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- OpenCV
- Pillow
- Streamlit
- Matplotlib

## Project Structure

```text
IndiSegNet/
│
├── data/
│   └── dataset/
│       ├── idd_classes.py
│       ├── idd_dataset.py
│       └── test_dataset.py
│
├── models/
│   ├── resnet_backbone.py
│   ├── mscf.py
│   ├── efr.py
│   ├── indisegnet.py
│   └── __init__.py
│
├── checkpoints/
│   └── IndiSegNet_Party2_Best_26.87_mIoU.pt
│
├── final_app.py
├── evaluate_party2.py
├── robustness_party2.py
├── inference_one.py
├── metrics.py
├── config.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/TulasiShetty1806/IndiSegNet.git
cd IndiSegNet
```

### 2. Create a virtual environment

For Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If necessary, install a compatible PyTorch and Torchvision version for your system using the official PyTorch installation guide:

https://pytorch.org/get-started/locally/

## Model Checkpoint Setup

The trained model checkpoint is distributed separately from the source code.

1. Open the repository's GitHub Releases section.
2. Download the final model checkpoint.
3. Create a folder named `checkpoints` in the project root.
4. Place the downloaded checkpoint inside that folder.

The expected file structure is:

```text
checkpoints/
└── IndiSegNet_Party2_Best_26.87_mIoU.pt
```

## Running the Application

After installing the dependencies and placing the checkpoint in the correct location, run:

```bash
streamlit run final_app.py
```

Open the local URL displayed in the terminal, usually:

http://localhost:8501

Upload a road-scene image to view:

- Original input image.
- Predicted semantic segmentation map.
- Segmentation overlay.
- Detected semantic classes.
- Inference time.

The application can perform inference without downloading the complete IDD dataset.

## Future Scope

- Improve segmentation accuracy through further model training.
- Explore additional feature extraction and refinement techniques.
- Experiment with larger training datasets.
- Improve performance under challenging road and weather conditions.
- Explore deployment for real-world road-scene understanding.

---

**Project:** IndiSegNet – Indian Road Scene Segmentation  
**Domain:** Deep Learning / Computer Vision  
**Task:** Semantic Image Segmentation
---

**Project:** IndiSegNet – Indian Road Scene Segmentation  
**Model:** IndiSegnet_Model – Final Selected Checkpoint(party 2)
**Task:** Semantic Image Segmentation
