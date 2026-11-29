# IndiSegNet – Indian Road Scene Segmentation

A deep-learning-based semantic segmentation project for understanding Indian road scenes using the IDD (India Driving Dataset).

The project implements an IndiSegNet-inspired architecture with a ResNet50 backbone, Multi-Scale Context Feature (MSCF) module, and Edge Feature Refinement (EFR) module.

## 1. Project Overview

The system takes a road-scene image as input and predicts pixel-level semantic classes.

**Main features**

- Semantic segmentation of Indian road scenes.
- 26 semantic classes.
- ResNet50-based feature extraction.
- MSCF and EFR feature-processing modules.
- Streamlit-based interactive application.
- Evaluation using mIoU, Dice score and pixel accuracy.
- Robustness evaluation under simulated image distortions.

## 2. Model Architecture

The architecture consists of:

1. **ResNet50 Backbone:** Extracts visual features from the input image.
2. **MSCF Module:** Captures contextual information at multiple scales.
3. **EFR Module:** Refines features to improve edge and boundary representation.
4. **Segmentation Head:** Produces 26-channel pixel-level class predictions.

Input image: 256 × 256 RGB  
Output logits: [B, 26, 256, 256]  
Ignore index: 255

**Implementation note:** MSCF and EFR are implemented as approximations of the concepts described in the referenced IndiSegNet research. This project does not claim an exact equation-level reproduction of the published architecture.

## 3. Dataset

The project uses the India Driving Dataset (IDD), designed for challenging Indian road and traffic scenarios.

The dataset is not included in this GitHub repository because of its size.

Dataset source: https://idd.insaan.iiit.ac.in/

The application does not require the dataset to perform inference.

## 4. Final Model

The final selected checkpoint is the Party 2 model.

| Metric            | Validation result |
| ----------------- | ----------------: |
| mIoU              |            26.87% |
| Mean Dice         |            35.83% |
| Pixel Accuracy    |            76.94% |
| Validation Loss   |            0.7375 |
| Number of classes |                26 |

These are the metrics recorded during the model's original validation run. They should not be interpreted as independent test-set results.

## 5. Robustness Evaluation

The final model was evaluated on a fixed 100-image validation subset under clean and simulated corrupted conditions.

| Condition      |   mIoU |
| -------------- | -----: |
| Clean images   | 26.16% |
| Gaussian noise | 11.09% |
| Blur           | 16.72% |
| Synthetic rain | 25.69% |
| Occlusion      | 23.95% |

The model showed greater sensitivity to Gaussian noise and blur. The rain and occlusion results apply only to the specific synthetic transformations used in the experiment.

## 6. Repository Structure

```text
indisegnet_starter/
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
├── requirements.txt
├── .gitignore
└── README.md
```

The checkpoint is distributed separately from the source repository because of its file size.

## 7. Installation

Requirements:

- Python
- pip
- Git

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd indisegnet_starter
```

Create a virtual environment:

**Windows:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

If PyTorch installation fails, install a compatible PyTorch and torchvision pair for your system using the official PyTorch installation guide.

## 8. Download the Model Checkpoint

Download the final IndiSegNet Model(party 2) checkpoint from the project's GitHub Release.

Create a folder named `checkpoints` in the project root and place the downloaded file inside it:

```text
checkpoints/
└── IndiSegNet_Party2_Best_26.87_mIoU.pt
```

The application expects this exact filename and location.

## 9. Run the Application

From the project root, with the virtual environment activated:

```bash
streamlit run final_app.py
```

Open the address displayed in the terminal, usually:

```text
http://localhost:8501
```

Upload a road-scene image to view:

- Original image
- Predicted segmentation map
- Segmentation overlay
- Detected semantic classes
- Inference time

The IDD dataset is not needed to run the application.

## 10. Limitations

- The model is trained on a limited subset of the IDD dataset.
- Validation metrics are not independent test-set metrics.
- MSCF and EFR are approximated implementations rather than verified exact reproductions of the research paper.
- Robustness tests use controlled synthetic transformations.
- Inference speed depends on the hardware being used.

## 11. Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- OpenCV
- Pillow
- Streamlit
- Matplotlib

---

**Project:** IndiSegNet – Indian Road Scene Segmentation  
**Model:** IndiSegnet_Model – Final Selected Checkpoint(party 2)
**Task:** Semantic Image Segmentation
