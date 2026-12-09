# NutriVision: ConvNeXt-Tiny + Google SigLIP + ANN Calorie Estimation System

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Hardware Acceleration](https://img.shields.io/badge/Hardware-NVIDIA%20RTX%203050%20(CUDA)%20%7C%20Apple%20Silicon%20(MPS)-76B900.svg)](https://developer.nvidia.com/cuda-gpus)
[![Python Version](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python)](https://python.org/)
[![UI Framework](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)
[![Food Catalog](https://img.shields.io/badge/Food%20Catalog-100%20Classes-blue.svg)]()
[![R2 Score](https://img.shields.io/badge/ANN%20Regressor%20R%C2%B2-0.9914-brightgreen.svg)]()

**Author:** ANUSHYA C  
**Registration Number:** 2648508  
**Department:** Department of Computer Science, Christ (Deemed to be University), Bangalore  
**Branch:** `feat/2k-convnext-siglip`  

---

## 1. Key Upgrades & Architecture Overview

**NutriVision** is a four-tier deep learning system for automated food recognition, topping detection, portion estimation, and calorie prediction across **100 Indian, Asian, Mexican, Middle Eastern, and Continental food classes**:

1. **Tier 1 — Visual Standardization (`utils/preprocessing.py`)**: Lanczos center crop ($224 \times 224$), grayscale denoising, and ImageNet normalization.
2. **Tier 2 — Supervised Fine-Tuned Dish Classifier (`ConvNeXt-Tiny`)**: Modern ConvNet architecture (`torchvision.models.convnext_tiny`) trained on **2,596 raw photos** expanded via zero-leakage PyTorch augmentation to **9,490 training images** ([`models/convnext_food_classifier.pt`](models/convnext_food_classifier.pt)).
3. **Tier 3 — Modern Vision-Language Probing (`Google SigLIP`)**: Replaces legacy 2021 CLIP with **Google SigLIP (`google/siglip-base-patch16-224`)** for multi-label topping detection and dual-archetype portion estimation with Human-in-the-Loop controls.
4. **Tier 4 — ANN Calorie Regressor (`models/ann_regressor.py`)**: PyTorch MLP with 16-D categorical embeddings + 5 continuous macro features trained on **10,000 records** across 100 classes (**$R^2 = 0.9914$**, **Validation MAE = $18.67\text{ kcal}$**).

Full academic report & viva guide: [`reports/NutriVision_Comprehensive_Report.md`](reports/NutriVision_Comprehensive_Report.md)

---

## 2. Verified Dataset & Experimental Metrics

### Dataset & Augmentation Scale (`data/dataset_stats.json`)
* **Culinary Classes:** **100** (`aloo_gobi` through `waffles`)
* **Raw Real Images:** **2,596** (downloaded across all 100 classes)
* **Stratified Split (Before Augmentation):** **1,898 Train (75%)** / **399 Val (15%)** / **299 Test (10%)**
* **Augmented Training Split:** **9,490 images** (`10,188` total images across splits)

![Data Augmentation Pipeline](reports/figures/fig_augmentation_pipeline.png)

### ConvNeXt-Tiny Unseen Test Results (`models/convnext_training_metadata.json`)
* **Best Validation Top-1 Accuracy:** **51.38%** (Epoch 12 / 18)
* **Unseen Test Top-1 Accuracy:** **48.16%** *(vs. 1.0% random guessing across 100 classes)*
* **Unseen Test Top-3 Accuracy:** **67.22%**
* **Unseen Test Top-5 Accuracy:** **72.91%**
* **Unseen Test Macro F1-Score:** **45.15%**
* **Cuisine Confusion Matrix Accuracy (299 Test Images):** Asian & ME **70%**, Healthy & Global **70%**, North/General Indian **70%**, Western & Continental **68%**, South Indian **67%**, Street Food **67%**.

![ConvNeXt-Tiny Training Curves](reports/figures/fig_convnext_training_curves.png)
![ConvNeXt-Tiny Confusion Matrix](reports/figures/fig_convnext_confusion_matrix.png)

### ANN Calorie Regressor Results (`models/calorie_regressor_metadata.json`)
* **Training Dataset:** **10,000 samples** across 100 classes (`data/food_nutrition_dataset.csv`)
* **Validation $R^2$ Score:** **0.9914**
* **Validation MAE:** **18.67 kcal**

![ANN Training Curves](reports/figures/fig_ann_training_curves.png)

---

## 3. Windows RTX 3050 Quickstart

### One-Command Launch (Pull, Resume 2k Dataset, Augment, Train & Start App)
```powershell
git pull origin feat/2k-convnext-siglip
python scripts/run_windows_pipeline.py
```

### Or Launch the App Directly (Weights Already Included!)
Since [`models/convnext_food_classifier.pt`](models/convnext_food_classifier.pt) and [`models/calorie_regressor.pt`](models/calorie_regressor.pt) are already saved in the repository:
```powershell
git pull origin feat/2k-convnext-siglip
streamlit run app.py
```

### Or Run Pipeline Steps Individually
```powershell
python scripts/build_2k_food_dataset.py --images-per-class 26 --workers 2
python scripts/augment_dataset.py --aug-factor 4 --min-per-class 75
python scripts/train_convnext.py --batch-size 32 --warmup-epochs 4 --finetune-epochs 14
streamlit run app.py
```

---

## 4. Repository Structure

```text
ML project/
├── app.py                                      # Minimalist SaaS Streamlit dashboard
├── requirements.txt                            # Dependencies (Python 3.11 + PyTorch + SigLIP)
├── models/
│   ├── cnn_classifier.py                       # Hybrid ConvNeXt-Tiny + Google SigLIP Vision Engine
│   ├── convnext_food_classifier.pt             # Trained 100-class ConvNeXt-Tiny weights (FP16, 56 MB)
│   ├── convnext_training_metadata.json         # Training history & unseen test metrics
│   ├── ann_regressor.py                        # 100-class ANN Calorie Regression MLP
│   ├── calorie_regressor.pt                    # Trained ANN weights (R²=0.9914)
│   └── calorie_regressor_metadata.json         # ANN training history & scaler stats
├── utils/
│   ├── nutrition_db.py                         # 100-class nutrition database + 10k CSV generator
│   ├── preprocessing.py                        # 4-stage visual preprocessing pipeline
│   └── recommendations.py                      # Goal-based dietary intelligence engine
├── scripts/
│   ├── run_windows_pipeline.py                 # Single-command dataset -> augment -> train -> app runner
│   ├── build_2k_food_dataset.py                # 2,000+ real image dataset downloader (100 classes)
│   ├── augment_dataset.py                      # Zero-leakage split + PyTorch augmentation generator
│   ├── train_convnext.py                       # Two-phase ConvNeXt-Tiny GPU fine-tuning & evaluation
│   ├── build_100_dish_benchmark.py             # 99-dish external benchmark script
│   └── generate_evaluation_graphs.py           # Benchmark evaluation plot generator
├── data/
│   ├── food_nutrition_dataset.csv              # 10,000-row Atwater nutrition dataset (100 classes)
│   ├── dataset_manifest.csv                    # 2,596-image dataset index
│   └── dataset_stats.json                      # Stratified split & augmentation counts
├── reports/
│   ├── NutriVision_Comprehensive_Report.md     # Complete academic report & viva study guide
│   └── figures/                                # Training curves, confusion matrix & augmentation charts
└── notebooks/
    └── NutriVision_Training.ipynb              # Updated demonstration notebook
```
