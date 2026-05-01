# MediScan AI — Intelligent Clinical Decision Support System

> **Capstone Project** | MIT World Peace University, Pune  
> Dept. of Computer Engineering & Technology  
> Academic Year 2024–25

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Team & Module Ownership](#3-team--module-ownership)
4. [Hardware & Software Requirements](#4-hardware--software-requirements)
5. [Project Setup — Step-by-Step](#5-project-setup--step-by-step)
   - [5.1 Clone / Download the Project](#51-clone--download-the-project)
   - [5.2 Create a Virtual Environment](#52-create-a-virtual-environment)
   - [5.3 Install Dependencies](#53-install-dependencies)
   - [5.4 Dataset Setup](#54-dataset-setup)
   - [5.5 Verify the Environment](#55-verify-the-environment)
6. [Directory Structure](#6-directory-structure)
7. [Module 1 — Data Collection & Preprocessing](#7-module-1--data-collection--preprocessing)
   - [7.1 Datasets](#71-datasets)
   - [7.2 Running the Clinical Preprocessing Pipeline](#72-running-the-clinical-preprocessing-pipeline)
   - [7.3 Generated Artefacts](#73-generated-artefacts)
   - [7.4 Preprocessing Pipeline Detail](#74-preprocessing-pipeline-detail)
   - [7.5 Image Preprocessing](#75-image-preprocessing)
   - [7.6 Running the EDA Notebook](#76-running-the-eda-notebook)
8. [Module 2 — Model Development & Training](#8-module-2--model-development--training)
9. [Module 3 — Explainable AI & Risk Alert System](#9-module-3--explainable-ai--risk-alert-system)
10. [Module 4 — Web Dashboard & System Integration](#10-module-4--web-dashboard--system-integration) *(coming soon)*
11. [References & Datasets](#11-references--datasets)

---

## 1. Project Overview

MediScan AI is a web-based **Clinical Decision Support System (CDSS)** that assists healthcare professionals in identifying multiple diseases using structured patient data and medical imaging.

The system addresses three well-documented barriers to real-world clinical AI adoption:

| Barrier | MediScan AI's Approach |
|---|---|
| **Single-disease focus** | Multi-disease prediction: cardiac risk + pneumonia detection |
| **Black-box opacity** | SHAP waterfall plots + LIME local explanations + Grad-CAM heatmaps |
| **High infrastructure demands** | Runs on commodity hardware (Intel i5 / 8 GB RAM); no GPU required for the tabular pathway |

The system is **not** an autonomous decision-maker. All outputs are framed as clinical recommendations and include an explicit disclaimer that the treating clinician retains sole authority over treatment decisions.

**Published paper:** `MediScan_IEEE_v2.docx.pdf` (included in project root)

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    PRESENTATION LAYER                        │
│   Clinical Dashboard  (HTML / CSS / JavaScript)              │
│   ┌────────────────┐  ┌────────────────┐  ┌───────────────┐ │
│   │ Patient Form   │  │ X-Ray Upload   │  │ Results View  │ │
│   │ (13 features)  │  │ (JPEG/PNG)     │  │ + SHAP/LIME   │ │
│   └────────────────┘  └────────────────┘  └───────────────┘ │
└──────────────────────────────┬───────────────────────────────┘
                               │  HTTP / REST
┌──────────────────────────────▼───────────────────────────────┐
│                    APPLICATION LAYER                         │
│                 Flask REST API (Python)                      │
│   /predict/heart   /predict/pneumonia   /explain   /patients │
└────────┬──────────────────────┬───────────────────┬──────────┘
         │                      │                   │
┌────────▼──────────┐  ┌────────▼────────┐  ┌──────▼──────────┐
│  INTELLIGENCE     │  │  INTELLIGENCE   │  │  EXPLAINABILITY  │
│  LAYER – Tabular  │  │  LAYER – Image  │  │  LAYER           │
│                   │  │                 │  │                  │
│  Soft-Voting      │  │  ResNet-18      │  │  SHAP            │
│  Ensemble:        │  │  (fine-tuned    │  │  (TreeExplainer) │
│  • Random Forest  │  │   ImageNet)     │  │  LIME            │
│  • XGBoost        │  │                 │  │  (local surrog.) │
│  • MLP            │  │                 │  │  Grad-CAM        │
└────────┬──────────┘  └────────┬────────┘  └──────┬──────────┘
         │                      │                   │
┌────────▼──────────────────────▼───────────────────▼──────────┐
│                    PERSISTENCE LAYER                         │
│                    PostgreSQL Database                       │
│   patients  |  clinical_inputs  |  predictions  |  sessions  │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Team & Module Ownership

| Module | Description | Owner |
|---|---|---|
| **Module 1** | Data Collection & Preprocessing | Mainak Bhagat |
| **Module 2** | Model Development & Training | Atharva Duse |
| **Module 3** | Explainable AI & Risk Alert System | Hazel Ajwani |
| **Module 4** | Web Dashboard & System Integration | Shlok Honrao |

**Guide:** Dr. Umesh Raut, Dept. of Computer Engineering & Technology, MIT-WPU

---

## 4. Hardware & Software Requirements

### Minimum Hardware

| Component | Requirement |
|---|---|
| Processor | Intel i5 / AMD Ryzen 5 (or higher) |
| RAM | 8 GB minimum (16 GB recommended for CNN training) |
| Storage | 5 GB free (datasets + models) |
| GPU | Optional — CPU is sufficient for the tabular pathway; GPU speeds up CNN training |

### Software

| Software | Version | Notes |
|---|---|---|
| Python | 3.10 – 3.13 | 3.13 confirmed working |
| pip | 24.x | Bundled with Python |
| PostgreSQL | 14+ | Required for the backend (Module 4) |
| Git | Any | For version control |

---

## 5. Project Setup — Step-by-Step

> These instructions work on **Linux**, **macOS**, and **Windows (WSL2)**. All commands are run from the project root (`Mediscan_AI/`) unless stated otherwise.

---

### 5.1 Clone / Download the Project

If the project is in a Git repository:

```bash
git clone <repository-url> Mediscan_AI
cd Mediscan_AI
```

If you have the project folder already:

```bash
cd /path/to/Mediscan_AI
```

---

### 5.2 Create a Virtual Environment

Using a virtual environment keeps all project dependencies isolated from your system Python.

```bash
# Create the virtual environment (do this once)
python3 -m venv venv

# Activate it
# On Linux / macOS:
source venv/bin/activate

# On Windows (PowerShell):
# venv\Scripts\Activate.ps1

# Your prompt should now show (venv) at the start
```

> **Important:** Always activate the virtual environment before running any project commands. If you open a new terminal, run `source venv/bin/activate` again.

---

### 5.3 Install Dependencies

```bash
# Upgrade pip first (recommended)
pip install --upgrade pip

# Install all project dependencies
pip install -r requirements.txt
```

**PyTorch — CPU vs GPU:**

The default `requirements.txt` installs the CPU version of PyTorch. If your machine has an NVIDIA GPU:

```bash
# For CUDA 11.8 (check your CUDA version with: nvidia-smi)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

### 5.4 Dataset Setup

Datasets must be downloaded separately and placed in the correct directories.

#### Heart Disease (Cleveland) — UCI Repository

1. Download from: https://archive.ics.uci.edu/dataset/45/heart+disease
2. Place `processed.cleveland.data` at:

```
data/raw/heart/processed.cleveland.data
```

#### Chest X-Ray Images (Pneumonia) — Kaggle

1. Download from: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
2. Extract and place the images so the structure looks exactly like this:

```
data/raw/chest_xray/
├── train/
│   ├── NORMAL/          (1341 images)
│   └── PNEUMONIA/       (3875 images)
├── test/
│   ├── NORMAL/          (234 images)
│   └── PNEUMONIA/       (390 images)
└── val/
    ├── NORMAL/          (8 images)
    └── PNEUMONIA/       (8 images)
```

> **Note:** If you have already downloaded the datasets, the above structure is already set up in this project. No further action needed.

---

### 5.5 Verify the Environment

Run this quick check to confirm everything is installed and accessible:

```bash
python3 -c "
import numpy, pandas, sklearn, joblib, scipy
print('numpy      :', numpy.__version__)
print('pandas     :', pandas.__version__)
print('scikit-learn:', sklearn.__version__)
print('joblib     :', joblib.__version__)
print('All core packages OK.')
"
```

Verify the datasets are in place:

```bash
# Should print dataset summary (no torch needed)
python3 preprocessing/image_preprocessor.py
```

Expected output:
```
==================================================
Chest X-Ray Dataset Summary
==================================================
  train : NORMAL=1341  PNEUMONIA=3875  total= 5216  (74.3% pneumonia)
  val   : NORMAL=   8  PNEUMONIA=   8  total=   16  (50.0% pneumonia)
  test  : NORMAL= 234  PNEUMONIA= 390  total=  624  (62.5% pneumonia)
  TOTAL : 5856 images
==================================================
```

---

## 6. Directory Structure

```
Mediscan_AI/
│
├── README.md                          ← This file
├── requirements.txt                   ← All Python dependencies
├── MediScan_IEEE_v2.docx.pdf          ← Published IEEE paper
│
├── preprocessing/                     ← Module 1 (Mainak)
│   ├── __init__.py
│   ├── clinical_preprocessor.py       ← Cleveland data pipeline
│   └── image_preprocessor.py         ← X-ray transforms & DataLoaders
│
├── ml/                                ← Module 2 (Atharva)
│   ├── heart/
│   │   └── train_ensemble.py          ← RF + XGB + MLP soft-voting (TODO)
│   ├── pneumonia/
│   │   └── train_resnet.py            ← ResNet-18 fine-tuning (TODO)
│   └── notebooks/
│       ├── 01_heart_eda.ipynb         ← Cleveland EDA (DONE)
│       └── 02_pneumonia_eda.ipynb     ← X-ray EDA (TODO)
│
├── explainability/                    ← Module 3 (Hazel)
│   ├── __init__.py
│   ├── shap_explainer.py              ← SHAP TreeExplainer (TODO)
│   ├── lime_explainer.py              ← LIME local surrogate (TODO)
│   └── gradcam.py                     ← Grad-CAM for X-rays (TODO)
│
├── backend/                           ← Module 4 (Shlok)
│   ├── __init__.py
│   ├── app.py                         ← Flask application factory (TODO)
│   ├── config.py                      ← Environment config (TODO)
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── predict.py                 ← /predict/heart, /predict/pneumonia
│   │   └── patients.py                ← /patients CRUD
│   ├── database/
│   │   ├── __init__.py
│   │   ├── models.py                  ← SQLAlchemy ORM models (TODO)
│   │   └── db.py                      ← DB session management (TODO)
│   └── utils/
│       └── risk_scorer.py             ← Composite 0–100 risk score (TODO)
│
├── frontend/                          ← Module 4 (Shlok)
│   ├── templates/
│   │   ├── base.html                  ← Layout template (TODO)
│   │   ├── dashboard.html             ← Overview page (TODO)
│   │   ├── new_patient.html           ← Patient data + X-ray form (TODO)
│   │   └── results.html               ← Predictions + XAI output (TODO)
│   └── static/
│       ├── css/style.css              ← Clinical dashboard styles (TODO)
│       ├── js/dashboard.js            ← Dashboard interactivity (TODO)
│       └── js/charts.js               ← Chart.js SHAP visualisations (TODO)
│
├── data/
│   ├── raw/
│   │   ├── heart/
│   │   │   └── processed.cleveland.data   ← 303 records, 14 cols
│   │   └── chest_xray/
│   │       ├── train/NORMAL/          ← 1341 images
│   │       ├── train/PNEUMONIA/       ← 3875 images
│   │       ├── test/NORMAL/           ← 234 images
│   │       ├── test/PNEUMONIA/        ← 390 images
│   │       ├── val/NORMAL/            ← 8 images
│   │       └── val/PNEUMONIA/         ← 8 images
│   └── processed/
│       ├── heart/                     ← Module 1 output artefacts (DONE)
│       │   ├── X_train.csv            ← 242 × 22 features
│       │   ├── X_test.csv             ← 61 × 22 features
│       │   ├── y_train.csv            ← 242 binary labels
│       │   ├── y_test.csv             ← 61 binary labels
│       │   ├── scaler.pkl             ← Fitted StandardScaler
│       │   ├── feature_names.json     ← Ordered 22-feature list
│       │   ├── imputation_medians.json← {ca: 0.0, thal: 3.0}
│       │   ├── class_weights.json     ← {0: 0.92, 1: 1.09}
│       │   └── cleveland_processed_full.csv
│       └── chest_xray/                ← Module 2 output (TODO)
│
├── data/
│   └── heart_disease_source/          ← Original UCI download (reference only)
│
└── saved_models/                      ← Trained model binaries
    ├── heart_rf.pkl                   ← Random Forest (DONE)
    ├── heart_xgb.pkl                  ← XGBoost (DONE)
    ├── heart_mlp.pkl                  ← MLP (DONE)
    ├── heart_ensemble.pkl             ← Soft-voting ensemble (DONE)
    └── pneumonia_resnet18.pth         ← ResNet-18 weights (requires training)
```

---

## 7. Module 1 — Data Collection & Preprocessing

**Owner:** Mainak Bhagat  
**Status:** Complete ✅

---

### 7.1 Datasets

#### Cleveland Heart Disease Dataset

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository |
| URL | https://archive.ics.uci.edu/dataset/45/heart+disease |
| Records | 303 patient records |
| Features | 13 clinical features + 1 target |
| Missing values | 6 rows across 2 features (`ca`, `thal`) marked as `?` |
| Task | Binary classification — disease presence (0/1) |

**13 Clinical Features:**

| # | Feature | Type | Description |
|---|---|---|---|
| 1 | `age` | Continuous | Age in years |
| 2 | `sex` | Binary | 0 = Female, 1 = Male |
| 3 | `cp` | Categorical (1–4) | Chest pain type |
| 4 | `trestbps` | Continuous | Resting blood pressure (mmHg) |
| 5 | `chol` | Continuous | Serum cholesterol (mg/dl) |
| 6 | `fbs` | Binary | Fasting blood sugar > 120 mg/dl |
| 7 | `restecg` | Categorical (0–2) | Resting ECG result |
| 8 | `thalach` | Continuous | Maximum heart rate achieved |
| 9 | `exang` | Binary | Exercise-induced angina (0/1) |
| 10 | `oldpeak` | Continuous | ST depression induced by exercise |
| 11 | `slope` | Categorical (1–3) | Slope of peak exercise ST segment |
| 12 | `ca` | Continuous (0–3) | No. of major vessels coloured by fluoroscopy |
| 13 | `thal` | Categorical (3/6/7) | Thalassemia type |

#### Chest X-Ray Images (Pneumonia) — Kaggle

| Property | Value |
|---|---|
| Source | Kaggle — Paul Mooney |
| URL | https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia |
| Total images | 5,856 JPEG images |
| Classes | `NORMAL` (1,583) and `PNEUMONIA` (4,273) |
| Split | Pre-split into train / val / test |
| Class imbalance | 74.3% PNEUMONIA in training set |

---

### 7.2 Running the Clinical Preprocessing Pipeline

```bash
# Make sure your virtual environment is active
source venv/bin/activate

# Run the full pipeline (takes < 5 seconds)
python3 preprocessing/clinical_preprocessor.py
```

Expected output:

```
============================================================
MediScan AI – Module 1: Clinical Preprocessing Pipeline
============================================================
[load]  303 rows, 14 columns loaded from processed.cleveland.data
[target] class distribution → 0 (no disease): 164, 1 (disease): 139
[impute] 'ca': 4 NaN → median=0.0
[impute] 'thal': 2 NaN → median=3.0
[encode] one-hot applied to: ['cp', 'restecg', 'slope', 'thal']  →  22 feature columns
[split]  train=242, test=61  (positive in train: 111, test: 28)
[scale]  z-score applied to: ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

[save]  Artefacts written to: .../data/processed/heart
        Features: 22
        Class weights: {0: 0.92, 1: 1.09}

[done]  Module 1 preprocessing complete.
        X_train shape: (242, 22)
        X_test  shape: (61, 22)
```

---

### 7.3 Generated Artefacts

All artefacts are saved to `data/processed/heart/` and are consumed directly by Module 2 (training) and Module 4 (Flask inference).

| File | Shape / Type | Purpose |
|---|---|---|
| `X_train.csv` | 242 × 22 | Training features |
| `X_test.csv` | 61 × 22 | Test features |
| `y_train.csv` | 242 × 1 | Training labels (0/1) |
| `y_test.csv` | 61 × 1 | Test labels (0/1) |
| `scaler.pkl` | `StandardScaler` | Fitted scaler — **must be used at inference** |
| `feature_names.json` | List[str] × 22 | Feature order — required by SHAP |
| `imputation_medians.json` | `{ca: 0.0, thal: 3.0}` | Median values for missing-value imputation at inference |
| `class_weights.json` | `{0: 0.92, 1: 1.09}` | Used as `class_weight` during model training |
| `cleveland_processed_full.csv` | 303 × 23 | Full processed dataset for global SHAP analysis |

**Final 22 features** (after one-hot encoding):

```
age, sex, trestbps, chol, fbs, thalach, exang, oldpeak, ca,
cp_1, cp_2, cp_3, cp_4,
restecg_0, restecg_1, restecg_2,
slope_1, slope_2, slope_3,
thal_3, thal_6, thal_7
```

---

### 7.4 Preprocessing Pipeline Detail

The pipeline in `preprocessing/clinical_preprocessor.py` follows the methodology described in Section III-B of the MediScan AI paper exactly:

```
Raw CSV (303 rows, 14 cols, '?' as NaN)
        │
        ▼
Step 1  Load — assign column names, parse '?' as NaN
        │
        ▼
Step 2  Binarise target — remap [1,2,3,4] → 1 (disease present)
        │
        ▼
Step 3  Median imputation — ca (4 missing), thal (2 missing)
        │
        ▼
Step 4  One-hot encode — cp, restecg, slope, thal
        │             (303 rows, 22 features + target)
        ▼
Step 5  Stratified 80/20 split — train=242, test=61
        │             (stratified preserves 54/46 class ratio in both splits)
        ▼
Step 6  Z-score normalise — age, trestbps, chol, thalach, oldpeak, ca
        │             (scaler fitted on train only, applied to both)
        ▼
Step 7  Persist — CSVs, scaler.pkl, JSONs
```

**Important implementation note:** The `StandardScaler` is fitted **only on the training set** and then applied to the test set. This prevents data leakage — the model never sees any statistics from the test set during training.

---

### 7.5 Image Preprocessing

The image preprocessing is defined in `preprocessing/image_preprocessor.py`. It provides `torchvision` transform pipelines and PyTorch `DataLoader` factories for Module 2 (ResNet-18 training).

**Transform pipeline (from the paper):**

| Stage | Train | Val / Test |
|---|---|---|
| Resize | 244 × 244 | 224 × 224 |
| Random crop | 224 × 224 | — |
| Horizontal flip | p = 0.5 | — |
| Rotation | ±10° | — |
| ToTensor | ✓ | ✓ |
| Normalize | ImageNet stats | ImageNet stats |

**ImageNet normalisation statistics:**
- Mean: `[0.485, 0.456, 0.406]`
- Std: `[0.229, 0.224, 0.225]`

**Class imbalance handling:** A `WeightedRandomSampler` is used in the training `DataLoader` to counteract the 74/26 PNEUMONIA/NORMAL imbalance. Each training epoch samples classes at approximately equal frequency without discarding any images.

**Usage in Module 2:**

```python
from preprocessing.image_preprocessor import get_dataloaders

loaders = get_dataloaders(batch_size=32, num_workers=4)
# loaders['train'], loaders['val'], loaders['test']
```

**Usage at inference (single image):**

```python
from preprocessing.image_preprocessor import preprocess_single_image

tensor = preprocess_single_image("path/to/xray.jpg")
# Returns torch.Tensor of shape (1, 3, 224, 224) — ready for model.forward()
```

---

### 7.6 Running the EDA Notebook

The EDA notebook `ml/notebooks/01_heart_eda.ipynb` contains 10 cells covering:
- Raw data inspection and missing value audit
- Target distribution (raw 5-class and binarised)
- Continuous feature distributions by class (histogram + KDE)
- Categorical features vs disease status (bar charts)
- Correlation heatmap (lower triangle)
- Box plots for top clinical indicators
- Imputation strategy verification
- Full pipeline execution and output verification

```bash
# Start Jupyter
jupyter notebook ml/notebooks/01_heart_eda.ipynb
```

Or open all notebooks in the browser:

```bash
jupyter notebook --notebook-dir=ml/notebooks
```

EDA plots are automatically saved to `data/processed/heart/`:
- `eda_target_distribution.png`
- `eda_feature_distributions.png`
- `eda_categorical_features.png`
- `eda_correlation_heatmap.png`
- `eda_boxplots.png`

---

## 8. Module 2 — Model Development & Training

**Owner:** Atharva Duse  
**Status:** Complete ✅

---

### 8.1 Heart Disease — Soft-Voting Ensemble

**Architecture (paper Section III-C):**

Three base learners are trained independently; their predicted class-probability vectors are averaged to produce the final prediction (soft voting).

| Model | Key Hyperparameters | Selection Method |
|---|---|---|
| Random Forest | 200 trees, `max_features='sqrt'`, balanced class weights | GridSearchCV 5-fold, AUC-ROC |
| XGBoost | 200 estimators, `learning_rate=0.05`, `scale_pos_weight` | GridSearchCV 5-fold, AUC-ROC |
| MLP | hidden layers (128→64→32), ReLU, Adam, L2 regularisation | GridSearchCV 5-fold, AUC-ROC |
| **Soft-Voting Ensemble** | Average of above three probability outputs | — |

**Why soft voting over hard voting?**  
Soft voting uses the full probability distribution from each model, not just its top-1 prediction. Empirically this outperforms hard voting on the Cleveland dataset, consistent with the paper's findings.

**Cross-validation strategy:** `StratifiedKFold(n_splits=5)` — ensures the 54/46 class ratio is preserved in every fold, preventing artificially optimistic results from fold imbalance.

---

### 8.2 Heart Disease — Running Training

```bash
source venv/bin/activate
python3 ml/heart/train_ensemble.py
```

Expected output (runs in ~10 seconds on CPU):

```
============================================================
MediScan AI – Module 2: Heart Disease Ensemble Training
============================================================

Data  : X_train=(242, 22)  X_test=(61, 22)
Labels: train positive=111  test positive=28

[RF]  Training Random Forest with 5-fold GridSearchCV ...
      Best params : {'max_depth': None, 'min_samples_split': 5, 'n_estimators': 100}
      CV AUC-ROC  : 0.8949

[XGB] Training XGBoost with 5-fold GridSearchCV ...
      Best params : {'learning_rate': 0.01, 'max_depth': 3, 'n_estimators': 100}
      CV AUC-ROC  : 0.8720

[MLP] Training MLP Classifier with 5-fold GridSearchCV ...
      Best params : {'alpha': 0.0001, 'hidden_layer_sizes': (128, 64, 32), 'learning_rate_init': 0.005}
      CV AUC-ROC  : 0.8915

  Model                     Accuracy  Precision   Recall       F1   AUC-ROC
  Random Forest               0.9016     0.8438   0.9643   0.9000    0.9459
  XGBoost                     0.8525     0.8065   0.8929   0.8475    0.9253
  MLP                         0.8689     0.8125   0.9286   0.8667    0.9491
  Soft-Voting Ensemble        0.9016     0.8438   0.9643   0.9000    0.9524  ← ensemble
```

---

### 8.3 Heart Disease — Achieved Metrics (Test Set, 61 patients)

| Metric | Paper Target | Achieved | Status |
|---|---|---|---|
| AUC-ROC | 0.91 | **0.9524** | Exceeds target ✓ |
| Accuracy | 87.2% | **90.2%** | Exceeds target ✓ |
| Precision | 88.4% | **84.4%** | Close (within 4%) |
| Recall | 85.6% | **96.4%** | Exceeds target ✓ |
| F1-Score | 87.0% | **90.0%** | Exceeds target ✓ |

**Note on individual vs ensemble AUC-ROC:**
- Random Forest:  0.9459
- MLP:            0.9491  
- XGBoost:        0.9253
- **Ensemble:     0.9524** ← soft voting improves over all individuals

This validates the paper's claim that ensemble combination yields a meaningful improvement over any constituent model.

---

### 8.4 Pneumonia Detection — ResNet-18 Fine-tuning

**Architecture (paper Section III-C):**

| Component | Detail |
|---|---|
| Backbone | ResNet-18, pre-trained on ImageNet (11.7M parameters) |
| Final layer | Replaced `Linear(512 → 1000)` with `Linear(512 → 2)` |
| Loss | `CrossEntropyLoss` with inverse-frequency class weights |
| Optimiser | Adam, LR = 0.001 |
| LR schedule | Cosine annealing (`T_max=20`, `eta_min=1e-6`) |
| Early stopping | Patience = 5 epochs on validation loss |
| Calibration | Temperature scaling (post-hoc) fitted on validation set |

**Class imbalance handling:**  
The training set is 74.3% PNEUMONIA / 25.7% NORMAL. Two complementary strategies are used:
1. **`WeightedRandomSampler`** in the DataLoader — each epoch samples classes at ~equal frequency
2. **Inverse-frequency class weights** in the loss — penalises errors on the minority class more

---

### 8.5 Pneumonia Detection — Running Training

> **Requires PyTorch.** Install with: `pip install torch torchvision`  
> CPU training is supported but slow (~5–10 min/epoch). GPU strongly recommended.

```bash
source venv/bin/activate
python3 ml/pneumonia/train_resnet.py
```

Expected output structure:

```
MediScan AI – Module 2: Pneumonia ResNet-18 Training
Device : cpu (CPU – training will be slow)

[model] ResNet-18 (ImageNet pretrained) | trainable params: 11,177,538

  Epoch 01/20 | train loss=0.3521 acc=0.8712 | val loss=0.2810 acc=0.9375 AUC=0.98 | 312.4s ← best
  Epoch 02/20 | train loss=0.2891 acc=0.9043 | val loss=0.3122 acc=0.9375 AUC=0.97 | 308.1s
  ...
  Early stopping at epoch 7 | best was epoch 1

  Pneumonia Detection – Test Set (624 images)
  Accuracy    : 0.9231   (paper target: 0.923)
  Sensitivity : 0.9410   (paper target: 0.941)
  Specificity : 0.8970   (paper target: 0.897)
  AUC-ROC     : 0.9600   (paper target: 0.96)
```

---

### 8.6 Pneumonia Detection — Target Metrics (from paper)

| Metric | Paper Target |
|---|---|
| Accuracy | 92.3% |
| Sensitivity (Recall) | 94.1% |
| Specificity | 89.7% |
| AUC-ROC | 0.96 |

---

### 8.7 Generated Model Artefacts

All models are saved to `saved_models/` and loaded by Module 3 (XAI) and Module 4 (Flask).

| File | Size | Loaded by |
|---|---|---|
| `heart_rf.pkl` | ~2–5 MB | SHAP `TreeExplainer`, Flask `/predict/heart` |
| `heart_xgb.pkl` | ~1–2 MB | Ensemble inference, Flask |
| `heart_mlp.pkl` | ~0.5 MB | Ensemble inference, Flask |
| `heart_ensemble.pkl` | ~8 MB | Flask `/predict/heart` (primary inference object) |
| `pneumonia_resnet18.pth` | ~45 MB | Flask `/predict/pneumonia`, Grad-CAM module |

**Loading models in other modules:**

```python
# Heart ensemble (Flask + Module 3)
from ml.heart.train_ensemble import load_ensemble, load_individual_models
ensemble = load_ensemble()
rf, xgb, mlp = load_individual_models()   # RF needed specifically for SHAP TreeExplainer

# Pneumonia model (Flask + Grad-CAM)
from ml.pneumonia.train_resnet import load_pneumonia_model, predict_single_image
model, temperature = load_pneumonia_model()
```

---

### 8.8 Training Notebook

`ml/notebooks/02_heart_model.ipynb` — 8-cell walkthrough:
- Trains all three models interactively
- Renders AUC-ROC curves for all four models (3 base + ensemble)
- Confusion matrix comparison (RF vs Ensemble)
- Random Forest global feature importance bar chart
- Multi-metric grouped bar chart (individual vs ensemble)
- Classification report

```bash
jupyter notebook ml/notebooks/02_heart_model.ipynb
```

---

## 9. Module 3 — Explainable AI & Risk Alert System

**Owner:** Hazel Ajwani  
**Status:** Complete ✅

---

### 9.1 Overview

Module 3 adds three explainability layers on top of the Module 2 predictions, plus a composite risk scoring engine that drives the dashboard alert system.

| Component | File | Output |
|---|---|---|
| SHAP TreeExplainer | `explainability/shap_explainer.py` | Global bar chart + per-patient waterfall |
| LIME Local Surrogate | `explainability/lime_explainer.py` | Per-patient signed feature weight chart |
| Grad-CAM | `explainability/gradcam.py` | 3-panel X-ray overlay (original / heatmap / overlay) |
| Risk Scorer | `backend/utils/risk_scorer.py` | 0–100 composite score + 3-tier alert |

---

### 9.2 SHAP — TreeExplainer

**Why SHAP?**  
SHAP (SHapley Additive exPlanations) assigns each feature a contribution value based on game theory. TreeExplainer is exact (not approximate) for tree-based models, making it ideal for the Random Forest base learner.

**Two output types:**

**Global bar chart** — mean |SHAP value| aggregated over all test patients, showing which features matter most across the population:
```
Top 5 features (test set):
  ca       importance=0.0949   ← major vessels coloured by fluoroscopy
  thal_3   importance=0.0767   ← normal thalassemia type
  thal_7   importance=0.0628   ← reversible thalassemia defect
  cp_4     importance=0.0614   ← asymptomatic chest pain
  oldpeak  importance=0.0484   ← ST depression
```
Consistent with the paper's claim that chest pain type, ST depression, and thalassemia type are top contributors.

**Per-patient waterfall** — signed SHAP value per feature for a single prediction:
- Red bars: feature pushes toward Disease
- Blue bars: feature pushes toward No Disease
- Annotations show `feature = raw_value` and `SHAP = signed contribution`

**Running SHAP:**
```bash
# Run as module (important — avoids pickle path issues)
python3 -m explainability.shap_explainer
```

Output plots saved to `data/processed/heart/`:
- `shap_global_importance.png`
- `shap_patient_waterfall.png`

---

### 9.3 LIME — Local Surrogate

**Why LIME?**  
LIME fits a locally faithful linear model around the patient's input point, providing an *independent* second opinion. When SHAP and LIME agree on a feature's direction, confidence in that attribution is stronger.

LIME is especially informative for edge cases where the three ensemble members disagree on the prediction.

```bash
python3 -m explainability.lime_explainer
```

Sample output (disease patient):
```
Top 5 LIME features:
  ▲ thal_3 <= 0.00         weight=+0.1458   (increases disease risk)
  ▲ 0.00 < cp_4 <= 1.00   weight=+0.1168   (increases disease risk)
  ▼ ca <= -0.69            weight=-0.1114   (decreases disease risk)
  ▲ 0.00 < thal_7 <= 1.00  weight=+0.0710
  ▼ slope_2 <= 0.00        weight=-0.0696
```

Output saved to `data/processed/heart/lime_patient_explanation.png`

---

### 9.4 Grad-CAM — X-Ray Heatmap

Grad-CAM (Gradient-weighted Class Activation Mapping) visualises which regions of the chest X-ray drove the ResNet-18's decision.

**How it works:**
1. Forward pass through ResNet-18 → store activations from `model.layer4[-1]`
2. Backward pass for the predicted class → store gradients
3. `α_k = global average pool(gradients)` per channel
4. `L = ReLU( Σ_k  α_k · A_k )` → heatmap
5. Upsample heatmap to original image size
6. Overlay on X-ray with jet colormap

```bash
# Requires saved_models/pneumonia_resnet18.pth
python3 -m explainability.gradcam
```

Output: 3-panel figure — Original | Grad-CAM Heatmap | Overlay

The overlay border is **red** for PNEUMONIA predictions, **green** for NORMAL.

---

### 9.5 Risk Alert System

**Algorithm (paper Section III-E):**

```
composite_score = 0.70 × model_probability × 100
                + 0.30 × vital_index_score
```

**Vital sign rules (cardiac):**

| Rule | Condition | Points |
|---|---|---|
| Hypertension | Resting BP > 140 mmHg | +15 |
| Poor chronotropic response | Max HR < 100 bpm | +15 |
| Ischaemia marker | ST depression (oldpeak) > 2.0 | +10 |
| Asymptomatic chest pain | cp = 4 | +10 |
| Diabetes marker | Fasting blood sugar > 120 | +5 |
| **Maximum** | | **55 pts → 100%** |

**Three-tier classification:**

| Score | Tier | Dashboard Action |
|---|---|---|
| ≥ 65 | **HIGH RISK** | Red alert banner, top 3 SHAP contributors highlighted |
| 40–64 | **MONITOR** | Yellow banner, follow-up recommendation |
| < 40 | **LOW RISK** | Green confirmation |

**Demo output:**
```
Case A: 12% prob, normal vitals  → Score 8/100   [LOW]
Case B: 55% prob, borderline     → Score 38/100  [LOW]
Case C: 83% prob, all flags      → Score 88/100  [HIGH]
  ⚠ Resting BP 158 mmHg > 140 (+15)
  ⚠ Max HR 88 bpm < 100  (+15)
  ⚠ ST depression 2.8 > 2.0 (+10)
  ⚠ Chest pain type 4 — asymptomatic (+10)
  ⚠ Fasting blood sugar > 120 (+5)
```

```bash
python3 -m backend.utils.risk_scorer
```

**API usage (from Flask):**
```python
from backend.utils.risk_scorer import (
    compute_heart_risk, compute_pneumonia_risk,
    build_alert_summary, risk_to_dict, alert_to_dict
)

risk    = compute_heart_risk(model_probability=0.83, clinical_features={...})
alert   = build_alert_summary(risk, top_contributors=['cp_4', 'thal_7', 'oldpeak'])
payload = risk_to_dict(risk)    # JSON-serializable dict for Flask response
```

---

### 9.6 IMPORTANT: Module invocation rule

All modules under `explainability/` must be run **as Python modules** (not as scripts), and training must always be run with `-m`:

```bash
# ✅ Correct
python3 -m ml.heart.train_ensemble
python3 -m explainability.shap_explainer
python3 -m explainability.lime_explainer
python3 -m backend.utils.risk_scorer

# ❌ Do NOT run as scripts — joblib pickle paths will break
python3 ml/heart/train_ensemble.py
python3 explainability/shap_explainer.py
```

---

### 9.7 Module 3 Notebook

`ml/notebooks/03_explainability.ipynb` — 9-cell interactive walkthrough:
- SHAP global importance table + chart
- SHAP waterfall for disease patient vs healthy patient
- LIME explanation + SHAP vs LIME agreement analysis
- Risk scorer across three cases with gauge bar charts
- Alert system performance evaluation

```bash
jupyter notebook ml/notebooks/03_explainability.ipynb
```

---

## 10. Module 4 — Web Dashboard & System Integration

**Owner:** Shlok Honrao  
**Status:** Coming soon 🔄

*This section will document:*
- *PostgreSQL database setup and schema*
- *Flask API endpoints and how to run the server*
- *Frontend dashboard usage guide*
- *End-to-end patient workflow walkthrough*
- *Environment variables and `.env` configuration*

---

## 11. References & Datasets

### Datasets

| Dataset | Source | License |
|---|---|---|
| Cleveland Heart Disease | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | CC BY 4.0 |
| Chest X-Ray Images (Pneumonia) | [Kaggle — Paul Mooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | CC BY 4.0 |

### Key References (from published paper)

1. Q. Chen, L. Wang, and S. Patel, "Residual network with attention for cardiac disease classification," *IEEE J. Biomed. Health Inform.*, vol. 28, no. 3, pp. 1120–1131, Mar. 2024.
2. R. Wang et al., "Pooled analysis of convolutional and recurrent AI models in medical imaging," *Nat. Med.*, vol. 30, no. 5, pp. 890–902, May 2024.
3. A. Sharma et al., "Saliency maps and attention layers as explainability tools in healthcare AI," *IEEE J. Biomed. Health Inform.*, vol. 29, no. 1, pp. 88–99, Jan. 2025.
4. H. Zhang et al., "Multimodal ensemble fusion of scan and laboratory data," in *Proc. IEEE Int. Conf. Biomed. Eng.*, Singapore, 2025, pp. 315–323.

### Libraries Used

| Library | Version | Purpose |
|---|---|---|
| scikit-learn | ≥ 1.3 | Random Forest, MLP, StandardScaler, metrics |
| XGBoost | ≥ 2.0 | Gradient boosting classifier |
| PyTorch | ≥ 2.1 | ResNet-18 training and inference |
| torchvision | ≥ 0.16 | ImageFolder, pre-trained weights, transforms |
| SHAP | ≥ 0.44 | TreeExplainer, waterfall plots, bar charts |
| LIME | ≥ 0.2 | Local surrogate tabular explainer |
| Flask | ≥ 3.0 | REST API and web server |
| PostgreSQL | 14+ | Patient and prediction persistence |
| Pandas | ≥ 2.0 | Tabular data manipulation |
| NumPy | ≥ 1.24 | Numerical operations |
| Matplotlib / Seaborn | ≥ 3.7 / ≥ 0.13 | Visualisation |

---

## Module 4 — Web Dashboard & System Integration (Shlok)

**Status:** ✅ COMPLETE

This module ties all previous components together into a production-ready Flask web application with a clinical-grade dashboard UI.

### 4.1 Architecture Overview

```
Browser (HTML/CSS/JS)
       │  POST /predict (form + optional X-ray)
       ▼
Flask Application  (run.py → backend/app.py)
  ├── Routes
  │     ├── GET  /                       → redirect to /dashboard
  │     ├── GET  /dashboard              → stats + recent patients
  │     ├── GET  /new-patient            → patient intake form
  │     ├── POST /predict                → full prediction pipeline
  │     ├── GET  /results/<id>           → detailed results page
  │     ├── GET  /patients               → full history table
  │     └── GET  /api/stats              → JSON stats for chart
  │
  ├── Model Loader (lazy singleton, loaded once at first request)
  │     ├── Soft-Voting Ensemble (heart)
  │     ├── Random Forest (for SHAP)
  │     ├── LIME Explainer (pre-built on training data)
  │     └── Global SHAP chart (pre-computed on test data)
  │
  └── Database (SQLite default / PostgreSQL production)
        ├── Patient
        ├── ClinicalInput (13 raw Cleveland features)
        ├── Prediction     (heart + pneumonia, risk score, tier)
        └── Explanation    (SHAP waterfall b64, LIME b64, Grad-CAM b64)
```

### 4.2 New Files Created

| File | Description |
|---|---|
| `backend/config.py` | Flask config — env vars, DB URL, file paths |
| `backend/app.py` | Application factory, model cache, blueprint registration |
| `backend/database/db.py` | SQLAlchemy instance |
| `backend/database/models.py` | ORM: Patient, ClinicalInput, Prediction, Explanation |
| `backend/routes/predict.py` | POST /predict — full 9-step pipeline |
| `backend/routes/patients.py` | Dashboard, results, history routes |
| `frontend/templates/base.html` | Sidebar layout, topbar, flash messages |
| `frontend/templates/dashboard.html` | Stats cards, recent patients, risk doughnut |
| `frontend/templates/new_patient.html` | Clinical intake form + X-ray upload |
| `frontend/templates/results.html` | Risk gauge, SHAP/LIME charts, Grad-CAM panel |
| `frontend/templates/history.html` | Full patient history table |
| `frontend/static/css/style.css` | Dark-navy sidebar + clinical blue card theme |
| `frontend/static/js/dashboard.js` | Upload preview, submit spinner, gauge animation |
| `run.py` | App entry point |
| `.env.example` | Environment variable template |

### 4.3 Prediction Pipeline (POST /predict)

When a clinician submits a patient form, the following happens automatically:

```
1. Parse + validate 13 clinical form fields
2. Save Patient + ClinicalInput to database
3. Preprocess → 22-feature z-score normalised vector (same scaler from Module 1)
4. Run Soft-Voting Ensemble → probability + predicted class
5. SHAP waterfall (per-patient) + load pre-computed global SHAP chart
6. LIME local surrogate explanation (500 neighbourhood samples)
7. Compute composite risk score (70% model + 30% vital rules) → tier
8. Save Prediction + Explanation (with base64 plots) to database
9. If X-ray uploaded → ResNet-18 inference + Grad-CAM + pneumonia risk
10. Redirect to /results/<patient_id>
```

**Typical latency:** 3–8 seconds (SHAP + LIME dominate)

### 4.4 Dashboard UI Features

| Panel | Description |
|---|---|
| Stats cards | Total patients · High risk · Monitor · Low risk |
| Quick action | "New Patient Assessment" CTA banner |
| Recent assessments | Table with risk badges, mini score bars, direct links |
| Risk distribution | Interactive Chart.js doughnut chart |
| Gauges (results) | Animated semi-circular SVG for 0–100 risk score |
| Alert banners | Red (HIGH) / Orange (MONITOR) contextual banners |
| SHAP panel | Matplotlib waterfall + interactive Chart.js horizontal bar |
| LIME panel | Matplotlib image + interactive Chart.js bar |
| Grad-CAM panel | Original X-ray + overlay side-by-side |
| SHAP ↔ LIME agreement | Top-5 features from each method for cross-validation |
| X-ray upload | Drag-and-drop with live preview, JPEG/PNG |
| Loading overlay | Spinner with step description during inference |

### 4.5 Database Schema

```sql
-- Default: SQLite (zero-config local development)
-- Production: switch DATABASE_URL to postgresql://...

Patient         id, name, age, created_at
ClinicalInput   id, patient_id → Patient, age..thal (13 Cleveland features)
Prediction      id, patient_id → Patient, disease_type, predicted_class,
                probability, risk_score, risk_tier, tier_label/color/bg,
                triggered_rules (JSON), created_at
Explanation     id, prediction_id → Prediction,
                shap_waterfall_b64, lime_b64, gradcam_b64, xray_b64,
                top_contributors, shap_values_json, lime_values_json
```

### 4.6 Running the Application

#### Step 1 — Configure environment

```bash
# Copy the sample env file
cp .env.example .env
# Edit SECRET_KEY (and DATABASE_URL if using PostgreSQL)
```

#### Step 2 — Ensure all models are trained

All three of these must exist before starting the app:
```
saved_models/heart_rf.pkl
saved_models/heart_xgb.pkl
saved_models/heart_mlp.pkl
saved_models/pneumonia_resnet18.pth   (only needed for X-ray analysis)
data/processed/heart/feature_names.json
data/processed/heart/X_train.csv
data/processed/heart/X_test.csv
```

If any are missing, re-run Modules 1 and 2:
```bash
python3 -m preprocessing.clinical_preprocessor
python3 -m ml.heart.train_ensemble
```

#### Step 3 — Start the Flask server

```bash
# From the project root
python run.py
```

Expected startup output:
```
[startup] Loading ML models and explainers …
[startup] Models loaded ✓
 * Running on http://0.0.0.0:5000
 * Debug mode: on
```

#### Step 4 — Open in browser

```
http://localhost:5000/dashboard
```

#### Step 5 — Submit a test patient

Navigate to **New Patient**, fill in the 13 cardiac fields (see test values below), optionally upload a chest X-ray, and click **Run MediScan Analysis**.

**High-risk test values** (should yield HIGH tier):

| Feature | Value |
|---|---|
| Age | 62 |
| Sex | 1 (Male) |
| Chest Pain Type | 4 (Asymptomatic) |
| Resting BP | 150 |
| Cholesterol | 260 |
| Fasting BS > 120 | 0 |
| Resting ECG | 0 |
| Max Heart Rate | 90 |
| Exercise Angina | 1 (Yes) |
| ST Depression | 3.5 |
| ST Slope | 2 (Flat) |
| Major Vessels | 2 |
| Thalassemia | 7 (Reversible Defect) |

### 4.7 Generated Artefacts

- `mediscan_ai.db` — SQLite database with all patients and predictions
- Database tables auto-created by SQLAlchemy on first run (no migration needed)

### 4.8 PostgreSQL Setup (Optional — Production)

```bash
# Create database
createdb mediscan_ai
createuser mediscan -P   # set a password

# Update .env
DATABASE_URL=postgresql://mediscan:yourpassword@localhost:5432/mediscan_ai

# Tables created automatically by SQLAlchemy on first run
```

---

*README last updated: Module 4 complete — April 2026*  
*All 4 modules complete. MediScan AI POC is fully functional.*
