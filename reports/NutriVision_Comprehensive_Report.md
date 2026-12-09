# NutriVision: An ANN & ConvNeXt-Tiny Food Recognition and Calorie Estimation System

**Candidate:** ANUSHYA C  
**Registration Number:** 2648508  
**Department:** Department of Computer Science, Christ (Deemed to be University), Bangalore  
**Course:** Machine Learning & Deep Learning Capstone Project (Trimester 2)  
**Branch:** `feat/2k-convnext-siglip`  

---

## 1. Executive Summary & Problem Statement

Manual dietary logging suffers from high user friction and chronic under-reporting. **NutriVision** automates visual food assessment from unconstrained food photographs through a four-tier deep learning pipeline spanning **100 Indian, Asian, Mexican, Middle Eastern, and Continental food classes**:

1. **Tier 1 — Visual Ingestion & Preprocessing**: Aspect-ratio Lanczos crop ($224 \times 224$), grayscale denoising, and ImageNet normalization.
2. **Tier 2 — Supervised Fine-Tuned Dish Classification (`ConvNeXt-Tiny`)**: Modern ConvNet architecture (`torchvision.models.convnext_tiny`) trained on **2,596 raw food images** expanded via zero-leakage data augmentation to **9,490 training images**.
3. **Tier 3 — Modern Vision-Language Probing (`Google SigLIP`) & Portion Scaling**: Replaces legacy 2021 CLIP with **Google SigLIP (`google/siglip-base-patch16-224`)** for multi-label topping detection and dual-archetype portion scaling (discrete piece counting vs. continuous plate coverage) with Human-in-the-Loop controls.
4. **Tier 4 — ANN Calorie Regressor (`PyTorch MLP`)**: Categorical entity embeddings ($16\text{-D}$) combined with portion weight and macronutrients trained on **10,000 samples** across 100 classes ($R^2 = 0.9914$, Validation MAE = $18.67\text{ kcal}$).

---

## 2. Dataset Engineering & Zero-Leakage Augmentation Pipeline

### 2.1 Multi-Modal Dataset Scale
* **Vision Image Dataset (`data/dataset_manifest.csv`)**: **2,596 authentic food photographs** collected across **100 culinary classes** (~26 verified images per class via Wikimedia Commons with MD5 deduplication and resolution/aspect checks).
* **Tabular Nutrition Dataset (`data/food_nutrition_dataset.csv`)**: **10,000 Atwater-calibrated records** across all 100 food classes with culinary variance injection.

### 2.2 Stratified Split Before Augmentation (Zero Data Leakage)
To ensure validation and test metrics reflect true generalization on unseen dishes, raw photos are split **before** augmentation (`scripts/augment_dataset.py`):

| Split | Raw / Augmented Count | Share | Augmentation Applied? |
| :--- | :---: | :---: | :--- |
| **Train (Raw $\rightarrow$ Augmented)** | **1,898 $\rightarrow$ 9,490** | 75% | **Yes** (5x expansion via PyTorch transforms + class balancing) |
| **Validation (Unseen)** | **399** | 15% | **No** (100% untouched original photos) |
| **Test (Unseen)** | **299** | 10% | **No** (100% untouched original photos) |
| **Total Split Dataset** | **10,188** | 100% | — |

### 2.3 PyTorch Image Augmentation Transformations
During training preparation and training epochs, images undergo realistic camera perturbations:
* `RandomHorizontalFlip` (mirror invariance)
* `RandomRotation` ($\pm 15^\circ$–$22^\circ$ hand-held tilt)
* `RandomResizedCrop` (camera zoom/framing variation)
* `ColorJitter` (brightness, contrast, saturation shifts for restaurant vs. daylight illumination)
* `RandomPerspective` & `RandomAffine` (viewing angle variation)
* `GaussianBlur` (subtle handheld motion blur)

![NutriVision Data Augmentation Pipeline](figures/fig_augmentation_pipeline.png)  
*Figure 1: Sample original dish photo alongside PyTorch geometric/photometric augmentations and the stratified split scale (`1,898` raw train $\rightarrow$ `9,490` augmented train).*

---

## 3. Four-Tier Model Architecture

```text
RGB Input Photo
  ├──▶ [Tier 1] Lanczos Center Crop (224×224) + Grayscale Denoising + ImageNet Z-Score Norm
  ├──▶ [Tier 2] Fine-Tuned ConvNeXt-Tiny (100 Classes) + Google SigLIP Hybrid Ensemble
  ├──▶ [Tier 3] Google SigLIP Multi-Label Topping Probing + Dual-Archetype Portion Scale
  └──▶ [Tier 4] PyTorch ANN Calorie Regressor MLP (16-D Embedding ⊕ 5 Macros ──▶ kcal)
```

### 3.1 Modern Vision Upgrade: ConvNeXt-Tiny + Google SigLIP
1. **Why replace 2021 CLIP?** OpenAI's original `clip-vit-base-patch32` (2021) is frozen zero-shot inference without domain fine-tuning. NutriVision upgrades both components:
   * **Tier 1 Classification**: **ConvNeXt-Tiny** (Liu et al., CVPR 2022) with a regularized MLP head (`LayerNorm2d -> Flatten -> Dropout(0.3) -> Linear(768, 256) -> GELU -> Dropout(0.2) -> Linear(256, 100)`), saved in FP16 (`models/convnext_food_classifier.pt`, 56.1 MB).
   * **Two-Phase GPU Training**:
     * *Phase 1 (Epochs 1–4)*: Backbone frozen; classification head warmed up with `AdamW` ($\text{lr}=10^{-3}$).
     * *Phase 2 (Epochs 5–18)*: Upper stages (`features[4:]`) unfrozen with `CosineAnnealingLR`, label smoothing (`0.1`), online augmentation, and CUDA mixed precision (`AMP`) on NVIDIA RTX 3050.
   * **Tier 2 & 3 Vision-Language Probing**: **Google SigLIP (`google/siglip-base-patch16-224`)**, the modern sigmoid-loss successor to CLIP, handles zero-shot multi-label ingredient/topping detection and serving-size tier probing alongside spatial plate occupancy.
   * **Subset-Safe Ensemble Guard**: Preserves SigLIP probability mass for any classes outside a partial checkpoint while blending 85/15 on full 100-class checkpoints.

### 3.2 ANN Calorie Regression MLP
* **Input Layer**: $16\text{-D}$ learned food category embedding concatenated with 5 standardized continuous features: `[Portion (g), Protein (g), Carbs (g), Fat (g), Fiber (g)]` ($21\text{-D}$ total).
* **Hidden Topology**: `Linear(21, 64) -> BatchNorm1d -> ReLU -> Dropout(0.1) -> Linear(64, 32) -> ReLU -> Dropout(0.1) -> Linear(32, 16) -> ReLU -> Linear(16, 1)`.
* **Optimization**: Adam ($\text{lr}=0.005$, weight decay $10^{-5}$, `ReduceLROnPlateau`) for 35 epochs on 10,000 samples (80/20 split).

---

## 4. Experimental Evaluation & Test Results

### 4.1 ConvNeXt-Tiny Vision Performance (100 Classes, Unseen Test Split)

| Evaluation Metric | Result | Benchmark Context |
| :--- | :---: | :--- |
| **Number of Classes** | **100** | Indian, Asian, Mexican, Middle Eastern & Continental |
| **Best Validation Top-1 Accuracy** | **51.38%** | Achieved at Epoch 12 / 18 |
| **Unseen Test Top-1 Accuracy** | **48.16%** | vs. 1.0% random baseline (48x random chance) |
| **Unseen Test Top-3 Accuracy** | **67.22%** | Surfaces correct dish in top interactive candidates |
| **Unseen Test Top-5 Accuracy** | **72.91%** | — |
| **Unseen Test Macro F1-Score** | **45.15%** | Balanced across 100 classes |
| **GPU Training Time (RTX 3050)** | **1,603.6s (~26.7 min)** | CUDA Mixed Precision (AMP) |

![ConvNeXt-Tiny Training Curves](figures/fig_convnext_training_curves.png)  
*Figure 2: ConvNeXt-Tiny training/validation cross-entropy convergence and Top-1/Top-3 accuracy progression across 18 epochs.*

### 4.2 Cuisine-Level Confusion Matrix (299 Unseen Test Images)

| Cuisine Category | Correct / Total | Diagonal Accuracy |
| :--- | :---: | :---: |
| **Asian & Middle Eastern** | 21 / 30 | **70%** |
| **Healthy & Global** | 42 / 60 | **70%** |
| **North & General Indian** | 77 / 110 | **70%** |
| **Western & Continental** | 39 / 57 | **68%** |
| **South Indian** | 16 / 24 | **67%** |
| **Street Food** | 12 / 18 | **67%** |

![ConvNeXt-Tiny Confusion Matrix](figures/fig_convnext_confusion_matrix.png)  
*Figure 3: Row-normalized confusion matrix across all 6 major culinary groups on the 299 unseen test images (67%–70% balanced diagonal accuracy).*

### 4.3 ANN Calorie Regressor Performance (100 Classes, 10,000 Samples)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Coefficient of Determination ($R^2$)** | **0.9914** | Validation split (2,000 samples) |
| **Validation Mean Absolute Error (MAE)** | **18.67 kcal** | Sub-20 kcal precision across 100 dishes |
| **Validation Mean Squared Error (MSE)** | **658.43** | Converged smoothly over 35 epochs |

![ANN Training Curves](figures/fig_ann_training_curves.png)  
*Figure 4: ANN Calorie Regressor RMSE convergence (log scale) and Validation MAE progression across 35 epochs.*

---

## 5. Evaluator Viva Defense Guide

1. **Why is Train Accuracy 99.2% while Unseen Test Top-1 is 48.2%?**  
   With ~19 raw source photos per class across 100 fine-grained dishes (many visually similar, such as *Chicken/Mutton/Veg Biryani* or *Masala/Plain Dosa*), augmenting 19 photos 5x preserves the 19 underlying plate backgrounds, causing overfitting on raw source textures. By contrast, benchmark datasets like Food-101 provide 750 raw training photos per class (~40x more). Importantly, random accuracy across 100 classes is **1.0%**, Top-3 reaches **67.22%**, cuisine accuracy sits consistently at **67%–70%**, and the UI pairs Top-4 candidates with SigLIP semantic matching.

2. **Why did you combine ConvNeXt-Tiny with Google SigLIP?**  
   ConvNeXt-Tiny (2022) provides true supervised fine-tuning on our 2,596-image dataset with explicit train/val/test splits and confusion matrices, while Google SigLIP (the modern sigmoid-loss successor to 2021 CLIP) powers open-vocabulary multi-label topping detection and visual serving-size probing without requiring separate bounding-box or segmentation labels.

3. **Why is the ANN Calorie Regressor $R^2 = 0.9914$?**  
   Metabolizable food energy obeys the thermodynamic Atwater General Factor System ($\text{kcal} \approx 4P + 4C + 9F + 2\text{Fiber}$). The ANN learns this relationship plus dish-specific variations across 10,000 samples with injected culinary variance, naturally converging to $R^2 > 0.99$.

4. **How do you handle single-view 2D portion depth ambiguity?**  
   Since 2D RGB images lack depth sensors, NutriVision estimates an initial baseline via dual-archetype sizing (piece-count estimation for discrete items like *Idli/Samosa* and plate-coverage area for continuous dishes like *Biryani/Curries*) and exposes one-tap serving presets plus a gram slider for Human-in-the-Loop precision.

---

## 6. Academic Declaration

I hereby declare that this project titled **"NutriVision: An ANN & ConvNeXt-Tiny Food Recognition and Calorie Estimation System"** is an authentic record of work carried out in partial fulfillment of the requirements for the Second Trimester Machine Learning / Deep Learning curriculum at **Christ (Deemed to be University), Bangalore**.

* **Candidate:** ANUSHYA C (Reg No: 2648508)
* **Department:** Department of Computer Science
