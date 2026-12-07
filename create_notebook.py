import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# NutriVision: ConvNeXt-Tiny + Google SigLIP + ANN Calorie Estimation System\n",
                "\n",
                "**Author**: ANUSHYA C  \n",
                "**Registration Number**: 2648508  \n",
                "**Institution**: Christ (Deemed to be University), Bangalore  \n",
                "**Department**: Department of Computer Science  \n",
                "\n",
                "---\n",
                "\n",
                "## 1. Project Overview\n",
                "\n",
                "**NutriVision** introduces a four-tier deep learning pipeline across **100 Indian, Asian, and Continental culinary classes**:\n",
                "\n",
                "1. **Tier 1 (Visual Standardization)**: Aspect-ratio Lanczos crop ($224 \\times 224$), grayscale denoising, and ImageNet normalization.\n",
                "2. **Tier 2 (Fine-Tuned ConvNeXt-Tiny Classifier)**: Modern ConvNet backbone fine-tuned on a **2,000+ image dataset** expanded via PyTorch geometric & photometric data augmentation (`RandomHorizontalFlip`, `RandomRotation`, `RandomResizedCrop`, `ColorJitter`, `RandomPerspective`, `GaussianBlur`).\n",
                "3. **Tier 3 (Google SigLIP + Spatial Scale Engine)**: Replaces legacy 2021 CLIP with **Google SigLIP (`google/siglip-base-patch16-224`)** for multi-label topping probing and serving-size estimation.\n",
                "4. **Tier 4 (ANN Calorie Regressor)**: Multi-Layer Perceptron with 16-D food class embeddings trained on **10,000 Atwater-calibrated samples** ($R^2 = 0.9914$)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import sys\n",
                "import json\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "from PIL import Image\n",
                "\n",
                "import torch\n",
                "import torch.nn as nn\n",
                "import torchvision.transforms as T\n",
                "\n",
                "PROJECT_ROOT = os.path.abspath(\"..\")\n",
                "if PROJECT_ROOT not in sys.path:\n",
                "    sys.path.insert(0, PROJECT_ROOT)\n",
                "\n",
                "from models.cnn_classifier import build_convnext_classifier, get_optimal_device\n",
                "from models.ann_regressor import CalorieRegressionANN, load_calorie_regressor, predict_calories\n",
                "from utils.nutrition_db import FOOD_CLASSES, get_nutrition_for_portion\n",
                "\n",
                "device = get_optimal_device()\n",
                "print(f\"NutriVision Compute Device: {device} | Culinary Classes: {len(FOOD_CLASSES)}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Dataset Scale & Image Augmentation Pipeline\n",
                "\n",
                "To prevent validation/test data leakage, raw images across the 100 classes (target **2,500+ raw photos**) are split **75% Train / 15% Val / 10% Test** *before* augmentation. Only the training split is augmented via PyTorch transforms (`scripts/augment_dataset.py`) to create **7,500+ training samples**."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "stats_path = os.path.join(PROJECT_ROOT, \"data\", \"dataset_stats.json\")\n",
                "if os.path.exists(stats_path):\n",
                "    with open(stats_path) as f:\n",
                "        ds_stats = json.load(f)\n",
                "    print(json.dumps({k: v for k, v in ds_stats.items() if k != \"per_class\"}, indent=2))\n",
                "\n",
                "aug_fig = os.path.join(PROJECT_ROOT, \"reports\", \"figures\", \"fig_augmentation_pipeline.png\")\n",
                "if os.path.exists(aug_fig):\n",
                "    plt.figure(figsize=(12, 6))\n",
                "    plt.imshow(Image.open(aug_fig))\n",
                "    plt.axis(\"off\")\n",
                "    plt.show()\n",
                "else:\n",
                "    print(\"Run `python scripts/build_2k_food_dataset.py` and `python scripts/augment_dataset.py` first.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Modern Vision Architecture: Fine-Tuned ConvNeXt-Tiny\n",
                "\n",
                "We replace zero-shot 2021 CLIP classification with a two-phase fine-tuned **ConvNeXt-Tiny** model (`torchvision.models.convnext_tiny`) trained with Label Smoothing Cross-Entropy (`0.1`), `AdamW`, `CosineAnnealingLR`, and CUDA mixed precision (`AMP`)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "cx_net = build_convnext_classifier(num_classes=len(FOOD_CLASSES), pretrained=False)\n",
                "print(cx_net.classifier)\n",
                "\n",
                "cx_meta_path = os.path.join(PROJECT_ROOT, \"models\", \"convnext_training_metadata.json\")\n",
                "if os.path.exists(cx_meta_path):\n",
                "    with open(cx_meta_path) as f:\n",
                "        cx_meta = json.load(f)\n",
                "    print(f\"Best Val Top-1: {cx_meta['best_val_top1_acc']}%\")\n",
                "    print(f\"Unseen Test Top-1: {cx_meta['test_top1_acc']}% | Top-3: {cx_meta['test_top3_acc']}% | Macro F1: {cx_meta['test_macro_f1']}%\")\n",
                "    \n",
                "    for fname in [\"fig_convnext_training_curves.png\", \"fig_convnext_confusion_matrix.png\"]:\n",
                "        fpath = os.path.join(PROJECT_ROOT, \"reports\", \"figures\", fname)\n",
                "        if os.path.exists(fpath):\n",
                "            plt.figure(figsize=(11, 5))\n",
                "            plt.imshow(Image.open(fpath))\n",
                "            plt.axis(\"off\")\n",
                "            plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. ANN Calorie & Macronutrient Regression Model (100 Classes, 10,000 Samples)\n",
                "\n",
                "$$\\text{Calories (kcal)} = f_{\\text{ANN}}(\\text{Embedding}(\\text{FoodClass}), \\text{Portion}(g), \\text{Protein}(g), \\text{Carbs}(g), \\text{Fat}(g), \\text{Fiber}(g))$$"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "dataset_path = os.path.join(PROJECT_ROOT, \"data\", \"food_nutrition_dataset.csv\")\n",
                "df = pd.read_csv(dataset_path)\n",
                "print(f\"Total ANN training records: {len(df):,} across {df['food_name'].nunique()} classes\")\n",
                "display(df.head())\n",
                "\n",
                "ann_meta_path = os.path.join(PROJECT_ROOT, \"models\", \"calorie_regressor_metadata.json\")\n",
                "if os.path.exists(ann_meta_path):\n",
                "    with open(ann_meta_path) as f:\n",
                "        ann_meta = json.load(f)\n",
                "    print(f\"ANN R² Score: {ann_meta['r2_score']:.4f} | Validation MAE: {ann_meta['val_mae_kcal']:.2f} kcal\")\n",
                "\n",
                "    plt.figure(figsize=(8, 4))\n",
                "    plt.plot(np.sqrt(ann_meta[\"history\"][\"train_loss\"]), label=\"Train RMSE (kcal)\")\n",
                "    plt.plot(np.sqrt(ann_meta[\"history\"][\"val_loss\"]), label=\"Val RMSE (kcal)\", linestyle=\"--\")\n",
                "    plt.yscale(\"log\")\n",
                "    plt.title(\"ANN Calorie Regressor Convergence (100 Classes)\")\n",
                "    plt.xlabel(\"Epoch\")\n",
                "    plt.ylabel(\"RMSE (kcal)\")\n",
                "    plt.legend()\n",
                "    plt.grid(True, alpha=0.3)\n",
                "    plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. End-to-End Hybrid Inference Pipeline Demo\n",
                "\n",
                "Runs ConvNeXt-Tiny (Tier 1) + Google SigLIP (Tiers 2 & 3) + PyTorch ANN (Tier 4) on a sample dish."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from models.cnn_classifier import load_food_classifier, classify_food_image\n",
                "\n",
                "model_pt = os.path.join(PROJECT_ROOT, \"models\", \"calorie_regressor.pt\")\n",
                "reg_model, reg_meta = load_calorie_regressor(model_pt, device=device)\n",
                "clf_model = load_food_classifier(device=device)\n",
                "\n",
                "test_img = Image.open(os.path.join(PROJECT_ROOT, \"sample_images\", \"biryani.jpg\"))\n",
                "top1, top_k, prep, toppings, q_info = classify_food_image(clf_model, test_img, device=device)\n",
                "\n",
                "portion_g = q_info[\"estimated_grams\"]\n",
                "nutri = get_nutrition_for_portion(top1[\"food_key\"], portion_grams=portion_g)\n",
                "pred_kcal = predict_calories(\n",
                "    reg_model, reg_meta, top1[\"food_key\"],\n",
                "    portion_g, nutri[\"protein\"], nutri[\"carbs\"], nutri[\"fat\"], nutri[\"fiber\"],\n",
                "    device=device\n",
                ")\n",
                "\n",
                "print(f\"Active Vision Backbone: {top1.get('active_backbone')}\")\n",
                "print(f\"Predicted Food: {top1['display_name']} ({top1['confidence']}%)\")\n",
                "print(f\"Estimated Portion: {q_info['serving_label']}\")\n",
                "print(f\"Predicted Calories (ANN): {pred_kcal:.1f} kcal\")\n",
                "print(f\"Macros -> Protein: {nutri['protein']}g | Carbs: {nutri['carbs']}g | Fat: {nutri['fat']}g\")"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbformat": 4,
            "nbformat_minor": 2
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

out_dir = os.path.join(os.path.dirname(__file__), "notebooks")
os.makedirs(out_dir, exist_ok=True)
nb_path = os.path.join(out_dir, "NutriVision_Training.ipynb")

with open(nb_path, "w") as f:
    json.dump(notebook, f, indent=2)

print(f"Created Jupyter Notebook: {nb_path}")
