# NutriVision: ConvNeXt-Tiny + Google SigLIP + ANN Calorie Estimation System

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Hardware Acceleration](https://img.shields.io/badge/Hardware-NVIDIA%20RTX%203050%20(CUDA)%20%7C%20Apple%20Silicon%20(MPS)-76B900.svg)](https://developer.nvidia.com/cuda-gpus)
[![Python Version](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python)](https://python.org/)
[![UI Framework](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)
[![Food Classes](https://img.shields.io/badge/Food%20Catalog-100%20Classes-blue.svg)]()
[![R2 Score](https://img.shields.io/badge/ANN%20Regressor%20R%C2%B2-0.9914-brightgreen.svg)]()

**Author**: ANUSHYA C  
**Registration Number**: 2648508  
**Department**: Department of Computer Science, Christ (Deemed to be University), Bangalore  
**Branch**: `feat/2k-convnext-siglip` (2,000+ Augmented Image Dataset + Modern ConvNeXt-Tiny & Google SigLIP Upgrade)

---

## 1. Key Upgrades in This Branch (Addressing Faculty Feedback)

1. **Expanded 100-Class Nutrition Catalog & 10,000-Row ANN Dataset**: Expanded [`utils/nutrition_db.py`](utils/nutrition_db.py) from 73 to **100 Indian, Asian, Mexican, Middle Eastern, and Continental food classes**, regenerated [`data/food_nutrition_dataset.csv`](data/food_nutrition_dataset.csv) (10,000 rows), and retrained [`models/calorie_regressor.pt`](models/calorie_regressor.pt) ($R^2 = 0.9914$, Validation MAE = $18.67\text{ kcal}$).
2. **2,000+ Real Food Image Dataset Builder**: [`scripts/build_2k_food_dataset.py`](scripts/build_2k_food_dataset.py) collects ~26 real food photos per class across all 100 classes (**2,500+ raw images**) with perceptual/MD5 deduplication and strict aspect/resolution checks.
3. **Zero-Leakage Data Augmentation Pipeline**: [`scripts/augment_dataset.py`](scripts/augment_dataset.py) performs a stratified **75% Train / 15% Val / 10% Test** split *before* augmentation, then expands the training set with `torchvision.transforms` (`RandomHorizontalFlip`, `RandomRotation`, `RandomResizedCrop`, `ColorJitter`, `RandomPerspective`, `GaussianBlur`) to **7,500+ training samples** while keeping Val/Test 100% untouched.
4. **Modern Vision Upgrade (Replacing 2021 CLIP)**:
   * **Tier 1 (Base Dish Classification)**: Two-phase fine-tuned **ConvNeXt-Tiny** (`torchvision.models.convnext_tiny`) trained on the 2,000+ augmented image dataset ([`scripts/train_convnext.py`](scripts/train_convnext.py)).
   * **Tier 2 (Multi-Label Toppings) & Tier 3 (Visual Quantity Scale)**: Upgraded from 2021 CLIP to **Google SigLIP (`google/siglip-base-patch16-224`)** + spatial occupancy analysis.

---

## 2. Four-Tier Pipeline Architecture

```
RGB Input Image
  ├──▶ [Tier 1] Visual Standardization (Lanczos 224×224 Crop, Grayscale, Z-Score Norm)
  ├──▶ [Tier 2] Fine-Tuned ConvNeXt-Tiny (100 Culinary Classes) + Google SigLIP Ensemble
  ├──▶ [Tier 3] Google SigLIP Multi-Label Topping Probing & Dual-Archetype Portion Scale
  └──▶ [Tier 4] PyTorch ANN Calorie Regressor MLP (16-D Embedding + 5 Macros -> kcal, R²=0.9914)
```

---

## 3. Windows RTX 3050 Quickstart (Training & App Launch)

Run these commands in **PowerShell** inside your activated Python 3.11 `.venv` on your Windows laptop:

### Step 1: Pull the New Branch
```powershell
git fetch origin
git checkout feat/2k-convnext-siglip
git pull origin feat/2k-convnext-siglip
```

### Step 2: Build the 2,000+ Food Image Dataset (~2–3 mins)
```powershell
python scripts/build_2k_food_dataset.py --images-per-class 26 --workers 8
```
*(Downloads ~2,500+ verified real food images across all 100 classes into `data/food_images_raw/`.)*

### Step 3: Split & Augment the Training Dataset (~1 min)
```powershell
python scripts/augment_dataset.py --aug-factor 4 --min-per-class 75
```
*(Creates stratified `train_augmented` with 7,500+ images, untouched `val` & `test` splits, and `reports/figures/fig_augmentation_pipeline.png`.)*

### Step 4: Fine-Tune ConvNeXt-Tiny on RTX 3050 CUDA (~5–10 mins)
```powershell
python scripts/train_convnext.py --batch-size 32 --warmup-epochs 4 --finetune-epochs 14
```
*(Trains with CUDA Mixed Precision AMP, evaluates Top-1 / Top-3 / Top-5 / Macro F1 on the unseen test split, saves `models/convnext_food_classifier.pt`, and plots `fig_convnext_training_curves.png` + `fig_convnext_confusion_matrix.png`.)*

### Step 5: Launch NutriVision Web App
```powershell
streamlit run app.py
```
*(On first launch, Google SigLIP `google/siglip-base-patch16-224` downloads once and caches locally, while Tier 1 automatically uses your freshly trained `ConvNeXt-Tiny` weights!)*

---

## 4. Repository Structure

```
ML project/
├── app.py                                 # Minimalist SaaS Streamlit dashboard
├── requirements.txt                       # Dependencies (Python 3.11 + PyTorch 2.5+ / transformers 4.46.3)
├── models/
│   ├── cnn_classifier.py                  # Hybrid ConvNeXt-Tiny + Google SigLIP Vision Engine
│   ├── ann_regressor.py                   # 100-class ANN Calorie Regression MLP
│   ├── calorie_regressor.pt               # Trained ANN weights (R²=0.9914)
│   └── calorie_regressor_metadata.json    # ANN training curves & scaler stats
├── utils/
│   ├── nutrition_db.py                    # 100-class nutrition database + 10k CSV generator
│   ├── preprocessing.py                   # 4-stage visual preprocessing pipeline
│   └── recommendations.py                 # Goal-based dietary intelligence engine
├── scripts/
│   ├── build_2k_food_dataset.py           # 2,000+ real image dataset downloader (100 classes)
│   ├── augment_dataset.py                 # Zero-leakage split + PyTorch augmentation generator
│   ├── train_convnext.py                  # Two-phase ConvNeXt-Tiny GPU fine-tuning & evaluation
│   ├── build_100_dish_benchmark.py        # 99-dish external benchmark script
│   └── generate_evaluation_graphs.py      # Publication-grade evaluation plot generator
├── data/
│   └── food_nutrition_dataset.csv         # 10,000-row Atwater nutrition dataset (100 classes)
└── notebooks/
    └── NutriVision_Training.ipynb         # Updated demonstration notebook
```
