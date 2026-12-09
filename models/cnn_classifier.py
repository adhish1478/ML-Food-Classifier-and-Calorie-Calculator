"""
NutriVision Deep Food Recognition Model (Modern Hybrid Architecture).
Upgrades legacy 2021 CLIP with a two-part modern vision architecture:
1. Tier 1 (Base Dish Classification): Fine-tuned ConvNeXt-Tiny CNN (trained on
   2,000+ augmented food images across 100 culinary classes). Falls back to
   Google SigLIP zero-shot if local ConvNeXt weights are not yet trained.
2. Tier 2 (Multi-Label Toppings) & Tier 3 (Visual Quantity Scale): Powered by
   Google SigLIP (google/siglip-base-patch16-224), the modern sigmoid-loss
   successor to CLIP, paired with spatial plate-occupancy analysis.
"""

import os
import sys
from typing import List, Dict, Any, Tuple
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from utils.nutrition_db import (
        FOOD_CLASSES, CLASS_TO_IDX, IDX_TO_CLASS, FOOD_DATABASE,
        TOPPINGS_DATABASE, get_serving_archetype
    )
except ImportError:
    import importlib
    import utils.nutrition_db
    importlib.reload(utils.nutrition_db)
    from utils.nutrition_db import (
        FOOD_CLASSES, CLASS_TO_IDX, IDX_TO_CLASS, FOOD_DATABASE,
        TOPPINGS_DATABASE, get_serving_archetype
    )
from utils.preprocessing import preprocess_food_image

# Comprehensive culinary natural-language descriptions across all 100 classes
FOOD_PROMPTS = {
    # --- Indian Specialties & Street Foods ---
    "vada_pav": "a mumbai vada pav spicy potato fritter in a bun with dry garlic chutney",
    "pav_bhaji": "a plate of spicy pav bhaji mashed vegetable curry with toasted buttered pav buns",
    "samosa": "crispy fried triangular indian samosa pastry stuffed with spiced potato and peas",
    "pani_puri": "pani puri golgappa hollow fried balls with spicy mint flavored water",
    "bhel_puri": "indian street bhel puri chaat puffed rice with sev and tangy chutneys",
    "chicken_biryani": "a plate of spiced chicken biryani with fragrant basmati rice and chicken",
    "mutton_biryani": "hyderabadi mutton biryani with spiced basmati rice and tender meat",
    "veg_biryani": "vegetable biryani or pulao with fragrant basmati rice and vegetables",
    "paneer_butter_masala": "paneer butter masala curry with cubes of cottage cheese in tomato gravy",
    "palak_paneer": "palak paneer spinach curry with white cottage cheese paneer cubes",
    "butter_chicken": "creamy butter chicken curry in rich spiced tomato sauce",
    "chicken_tikka": "tandoori chicken tikka pieces grilled with spices",
    "masala_dosa": "a crispy golden south indian masala dosa crepe with spiced potato filling",
    "plain_dosa": "thin crispy south indian plain dosa crepe served with chutney",
    "idli": "steamed white south indian idli rice cakes served with sambar",
    "medu_vada": "crispy golden south indian medu vada lentil doughnut fritter",
    "poha": "maharashtrian kanda poha flattened rice with roasted peanuts and turmeric",
    "upma": "south indian rava upma semolina breakfast with vegetables",
    "chole_bhature": "spiced chickpea chole curry with large puffy deep fried bhature bread",
    "dal_makhani": "creamy black dal makhani lentil curry",
    "dal_tadka": "yellow dal tadka lentil curry tempered with cumin and chili",
    "rajma_chawal": "red kidney bean rajma curry with white steamed rice",
    "aloo_paratha": "stuffed aloo paratha indian flatbread with potato filling and butter",
    "paneer_paratha": "stuffed paneer paratha indian flatbread with cottage cheese",
    "poori_bhaji": "puffy deep fried golden poori with spiced potato bhaji curry",
    "khichdi": "comforting moong dal and rice khichdi with ghee",
    "curd_rice": "south indian curd rice tempered with mustard seeds and curry leaves",
    "uttapam": "thick south indian uttapam pancake topped with onions and tomatoes",
    "dhokla": "spongy yellow steamed khaman dhokla with mustard seeds",
    "roti_naan": "tandoori butter naan or whole wheat indian roti flatbread",
    "fish_curry": "spiced coastal fish curry in coconut and tomato gravy",
    "egg_curry": "boiled egg curry in rich indian spiced masala gravy",
    "gulab_jamun": "sweet round brown gulab jamun soaked in sugar syrup",
    "rasgulla": "spongy white sweet rasgulla balls soaked in light syrup",
    "jalebi": "bright orange spiral crispy fried jalebi soaked in sugar syrup",
    "kheer": "indian rice kheer payasam sweet milk pudding with nuts",
    "gajar_halwa": "warm red gajar ka halwa carrot pudding with dry fruits",
    "chai": "a cup of hot indian spiced masala chai milk tea",
    "lassi": "a glass of creamy sweet lassi or mango yogurt drink",
    "chana_masala": "spiced chickpea chana masala curry cooked in tomato onion gravy",
    "kadai_paneer": "kadai paneer cottage cheese cooked with bell peppers and spices",
    "malai_kofta": "golden fried malai kofta dumplings in rich creamy gravy",
    "aloo_gobi": "dry spiced aloo gobi cauliflower and potato stir fry",
    "baingan_bharta": "smoky roasted eggplant baingan bharta mash with green peas",
    "tandoori_chicken": "charred red tandoori roasted chicken leg and breast pieces",
    "hyderabadi_haleem": "rich hyderabadi haleem wheat and meat stew topped with fried onions",
    "pongal": "south indian ven pongal rice and lentil porridge tempered with black pepper",
    "kachori": "crispy flaky stuffed round indian kachori snack",
    "pakora": "crispy golden indian onion pakora vegetable fritters",
    "sabudana_khichdi": "tapioca pearl sabudana khichdi with peanuts and curry leaves",
    "kulfi": "traditional creamy malai pista kulfi frozen indian dessert",

    # --- Western, Mexican & Continental Favorites ---
    "pizza": "a cheesy slice of pizza with melted cheese and toppings",
    "burger": "a juicy hamburger cheeseburger with bun and patty",
    "french_fries": "golden crispy potato french fries",
    "caesar_salad": "fresh chicken caesar salad with green lettuce and dressing",
    "spaghetti_bolognese": "spaghetti pasta with rich bolognese meat sauce",
    "grilled_chicken": "herb grilled chicken breast with vegetables",
    "sandwich": "a club sandwich with bread layers and fillings",
    "steak": "a grilled beef steak fillet",
    "hot_dog": "a hot dog sausage in a bun with mustard and ketchup",
    "tacos": "mexican tacos with meat filling and vegetables in tortilla",
    "lasagna": "a slice of baked cheesy italian lasagna pasta",
    "macaroni_cheese": "creamy cheesy macaroni and cheese pasta bowl",
    "fried_chicken": "crispy golden deep fried chicken drumstick",
    "pancakes": "a stack of fluffy buttermilk pancakes with syrup",
    "waffles": "golden belgian waffles with waffle squares and syrup",
    "croissant": "flaky golden butter croissant pastry",
    "chocolate_cake": "a slice of rich dark chocolate fudge cake",
    "ice_cream": "a scoop of ice cream sundae in a bowl",
    "burrito_bowl": "mexican burrito rice bowl with black beans salsa and guacamole",
    "quesadilla": "toasted tortilla cheese quesadilla wedges",
    "risotto": "creamy italian mushroom risotto rice dish",
    "paella": "spanish saffron paella rice pan with seafood and peppers",
    "french_toast": "golden pan fried french toast slices dusted with sugar",
    "omelette": "folded golden cheese and vegetable omelette",
    "donut": "sweet glazed ring doughnut pastry",
    "cheesecake": "a creamy baked slice of new york cheesecake",
    "brownie": "rich dark chocolate fudge brownie square",

    # --- Asian & Middle Eastern Specialties ---
    "momos": "steamed white momos dumplings with red spicy dipping sauce",
    "fried_rice": "chinese chicken fried rice with vegetables",
    "sushi": "fresh salmon sushi rolls with rice and seaweed",
    "dim_sum": "steamed dim sum dumplings in a bamboo basket",
    "ramen": "a steaming bowl of japanese ramen noodles with egg and broth",
    "pad_thai": "thai pad thai stir fried noodles with peanuts and lime",
    "spring_rolls": "crispy fried golden spring rolls",
    "pho": "vietnamese pho noodle soup bowl with herbs and broth",
    "bibimbap": "korean bibimbap rice bowl topped with colorful vegetables and egg",
    "falafel_wrap": "crispy chickpea falafel pita wrap with veggies and tahini",
    "hummus_pita": "creamy chickpea hummus plate served with pita bread",
    "hakka_noodles": "indo chinese stir fried hakka noodles with cabbage and peppers",
    "manchurian": "crispy vegetable manchurian balls in savory indo chinese sauce",

    # --- Healthy & Breakfast Essentials ---
    "oatmeal": "a bowl of warm oatmeal porridge or rolled oats cereal",
    "boiled_eggs": "hard boiled eggs sliced in half showing yellow yolks",
    "scrambled_eggs": "soft fluffy scrambled yellow eggs",
    "avocado_toast": "sliced or mashed green avocado on toasted sourdough bread",
    "greek_yogurt": "a bowl of thick creamy white greek yogurt",
    "fruit_salad": "a fresh colorful mixed fruit salad bowl",
    "green_salad": "a fresh green leafy garden salad",
    "grilled_salmon": "a grilled pink salmon fish fillet with lemon",
    "vegetable_curry": "mixed vegetable curry with spices and vegetables",
}

FOOD_KEYS = [k for k in FOOD_DATABASE.keys() if k in FOOD_PROMPTS]
DEFAULT_CONVNEXT_PATH = os.path.join(PROJECT_ROOT, "models", "convnext_food_classifier.pt")


def get_optimal_device() -> torch.device:
    """
    Returns optimal accelerator: CUDA on Windows RTX 3050, MPS on M1 Mac, or CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def build_convnext_classifier(num_classes: int = len(FOOD_CLASSES), pretrained: bool = False) -> nn.Module:
    """
    Builds a modern ConvNeXt-Tiny classifier (Liu et al., CVPR 2022) with a
    regularized 2-layer MLP head over the 768-D pooled representation.
    """
    weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features  # 768
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
    )
    return model


def compute_spatial_occupancy(image: Image.Image) -> float:
    """
    Computes visual canvas occupancy and food mass area fraction using luminance-contrast
    and color saturation thresholds relative to peripheral border background.
    """
    try:
        thumb = image.convert("RGB").resize((224, 224))
        arr = np.array(thumb, dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        border_pixels = np.concatenate([
            gray[0:15, :].flatten(),
            gray[-15:, :].flatten(),
            gray[:, 0:15].flatten(),
            gray[:, -15:].flatten()
        ])
        bg_mean = float(np.mean(border_pixels))
        bg_std = float(max(15.0, np.std(border_pixels)))
        diff = np.abs(gray - bg_mean)

        max_c = np.max(arr, axis=-1)
        min_c = np.min(arr, axis=-1)
        sat = np.where(max_c > 0, (max_c - min_c) / (max_c + 1e-5), 0.0)

        is_fg = (diff > 1.2 * bg_std) | (sat > 0.25)
        return float(np.clip(np.mean(is_fg), 0.15, 0.95))
    except Exception:
        return 0.50


class FoodClassifier:
    """
    NutriVision Modern Three-Tier Vision Pipeline:
    - Tier 1: Fine-Tuned ConvNeXt-Tiny CNN (trained on 2,000+ augmented food images
      across 100 classes), seamlessly paired with Google SigLIP fallback if weights
      have not yet been trained.
    - Tier 2: Multi-Label Ingredient & Topping Probing via Google SigLIP.
    - Tier 3: Visual Quantity & Serving Size Estimation via SigLIP + Spatial Occupancy.
    """

    def __init__(
        self,
        model_id: str = "google/siglip-base-patch16-224",
        convnext_path: str = DEFAULT_CONVNEXT_PATH,
        device: torch.device = None
    ):
        if device is None:
            device = get_optimal_device()
        self.device = device
        self.model_id = model_id
        self.convnext_path = convnext_path

        # 1. Load Fine-Tuned ConvNeXt-Tiny if trained weights exist
        self.convnext_model = None
        self.convnext_classes = None
        self.convnext_transform = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        if convnext_path and os.path.exists(convnext_path):
            try:
                try:
                    ckpt = torch.load(convnext_path, map_location=device, weights_only=True)
                except TypeError:
                    ckpt = torch.load(convnext_path, map_location=device)
                except Exception:
                    ckpt = torch.load(convnext_path, map_location=device, weights_only=False)

                if isinstance(ckpt, dict) and "state_dict" in ckpt:
                    state_dict = {k: v.float() if torch.is_floating_point(v) else v for k, v in ckpt["state_dict"].items()}
                    cls_names = ckpt.get("class_names", FOOD_CLASSES)
                else:
                    state_dict = {k: v.float() if torch.is_floating_point(v) else v for k, v in ckpt.items()}
                    cls_names = FOOD_CLASSES

                net = build_convnext_classifier(num_classes=len(cls_names), pretrained=False)
                net.load_state_dict(state_dict)
                net.to(device).eval()
                self.convnext_model = net
                self.convnext_classes = cls_names
                print(f"[NutriVision] Loaded Fine-Tuned ConvNeXt-Tiny ({len(cls_names)} classes) on {device}.")
            except Exception as exc:
                print(f"[NutriVision] Warning: Could not load ConvNeXt weights ({exc}). Falling back to SigLIP.")

        # 2. Load Google SigLIP (modern sigmoid-loss successor to CLIP)
        from transformers import SiglipProcessor, SiglipModel
        print(f"[NutriVision] Loading Google SigLIP Vision-Language Backbone ({model_id}) on {device}...")
        try:
            self.processor = SiglipProcessor.from_pretrained(model_id, local_files_only=True)
            self.vlm_model = SiglipModel.from_pretrained(model_id, local_files_only=True).to(device)
        except Exception:
            self.processor = SiglipProcessor.from_pretrained(model_id)
            self.vlm_model = SiglipModel.from_pretrained(model_id).to(device)
        self.vlm_model.eval()
        # Backward-compat alias
        self.model = self.vlm_model

        self.food_keys = FOOD_KEYS
        self.candidate_texts = [f"a photo of {FOOD_PROMPTS[k]}" for k in self.food_keys]

        self.topping_keys = list(TOPPINGS_DATABASE.keys())
        self.topping_texts = []
        for k in self.topping_keys:
            desc = TOPPINGS_DATABASE[k]["prompt"]
            self.topping_texts.append(f"a photo of food topped with {desc}")
            self.topping_texts.append(f"a photo of food without any {desc}")

        self.quantity_texts = []
        for k in self.food_keys:
            arch = get_serving_archetype(k)
            name = FOOD_DATABASE[k]["display_name"].lower()
            uname = arch["unit_name"].lower()
            stype = arch["serving_type"]

            if stype == "discrete":
                if uname in name or name in uname:
                    self.quantity_texts.extend([
                        f"a photo of one single {name}",
                        f"a photo of two {name}s on a plate",
                        f"a photo of three or four {name}s",
                        f"a photo of a large plate or platter with many {name}s"
                    ])
                else:
                    self.quantity_texts.extend([
                        f"a photo of one single {uname} of {name}",
                        f"a photo of two {uname}s of {name}",
                        f"a photo of three or four {uname}s of {name}",
                        f"a photo of a large plate or platter with many {uname}s of {name}"
                    ])
            else:
                self.quantity_texts.extend([
                    f"a photo of a small mini snack portion of {name} in a small cup or bowl",
                    f"a photo of a standard regular single serving plate of {name}",
                    f"a photo of a large generous hearty portion of {name}",
                    f"a photo of a huge overflowing family sharing platter of {name}"
                ])

        print(f"[NutriVision] Precomputing SigLIP text embeddings ({len(self.food_keys)} dishes, {len(self.topping_keys)} toppings)...")
        self.base_text_embeds = self._encode_texts_chunked(self.candidate_texts, batch_size=64)
        self.topping_text_embeds = self._encode_texts_chunked(self.topping_texts, batch_size=64)
        self.quantity_text_embeds = self._encode_texts_chunked(self.quantity_texts, batch_size=64).view(len(self.food_keys), 4, -1)

        mode_str = "ConvNeXt-Tiny (Fine-Tuned) + SigLIP" if self.convnext_model is not None else "Google SigLIP Zero-Shot"
        print(f"[NutriVision] Vision Engine Ready ({mode_str})!")

    def _encode_texts_chunked(self, texts: List[str], batch_size: int = 64) -> torch.Tensor:
        embeds_list = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i : i + batch_size]
                inputs = self.processor(
                    text=chunk,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)
                res = self.vlm_model.get_text_features(**inputs)
                feats = res.pooler_output if hasattr(res, "pooler_output") else res
                feats = feats / feats.norm(dim=-1, keepdim=True)
                embeds_list.append(feats)
        return torch.cat(embeds_list, dim=0)

    def _encode_image_siglip(self, rgb_img: Image.Image) -> torch.Tensor:
        img_inputs = self.processor(images=rgb_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            res_img = self.vlm_model.get_image_features(**img_inputs)
            i_feat = res_img.pooler_output if hasattr(res_img, "pooler_output") else res_img
            return i_feat / i_feat.norm(dim=-1, keepdim=True)

    @property
    def active_backbone_name(self) -> str:
        if self.convnext_model is not None:
            return "Fine-Tuned ConvNeXt-Tiny + Google SigLIP"
        return "Google SigLIP (ViT-B/16) Zero-Shot"

    def estimate_quantity(
        self,
        image: Image.Image,
        food_key: str,
        img_embeds: torch.Tensor = None
    ) -> Dict[str, Any]:
        """
        Tier 3: Visual Quantity & Serving Size Estimation via SigLIP + Spatial Occupancy.
        """
        if food_key not in self.food_keys:
            food_key = self.food_keys[0]

        if img_embeds is None:
            img_embeds = self._encode_image_siglip(image.convert("RGB"))

        food_idx = self.food_keys.index(food_key)
        q_embed = self.quantity_text_embeds[food_idx]

        with torch.no_grad():
            logit_scale = self.vlm_model.logit_scale.exp()
            sims = (img_embeds @ q_embed.T) * logit_scale
            probs = sims.softmax(dim=-1).squeeze(0).cpu().tolist()

        arch = get_serving_archetype(food_key)
        stype = arch["serving_type"]
        occupancy = compute_spatial_occupancy(image)

        if stype == "discrete":
            tier_names = ["1 Piece", "2 Pieces", "3–4 Pieces", "5+ Pieces"]
            factors = [1.0, 2.0, 3.5, 5.0]
            unit_w = arch["unit_weight_g"]
            unit_name = arch["unit_name"]
            best_i = int(np.argmax(probs))
            expected_f = sum(p * f for p, f in zip(probs, factors))
            final_f = 0.65 * factors[best_i] + 0.35 * expected_f

            if occupancy < 0.40:
                final_f *= 0.85
            elif occupancy > 0.80:
                final_f *= 1.10

            est_grams = round(max(30.0, final_f * unit_w), 0)
            conf = round(probs[best_i] * 100.0, 1)

            serving_label = f"{tier_names[best_i]} (~{est_grams:.0f}g)"
            description = (
                f"Visual piece-count probe identified {tier_names[best_i]} of {unit_name} "
                f"({conf}% confidence) with {occupancy*100:.0f}% plate canvas occupancy."
            )
        else:
            tier_names = ["Small / Snack", "Regular Serving", "Generous Portion", "Sharing Platter"]
            factors = [0.65, 1.0, 1.40, 1.85]
            def_portion = arch["default_portion_g"]
            unit_name = "serving"
            best_i = int(np.argmax(probs))
            expected_f = sum(p * f for p, f in zip(probs, factors))
            final_f = 0.65 * factors[best_i] + 0.35 * expected_f

            if occupancy < 0.35:
                final_f *= 0.85
            elif occupancy > 0.80:
                final_f *= 1.10

            est_grams = round(max(50.0, final_f * def_portion), 0)
            conf = round(probs[best_i] * 100.0, 1)

            serving_label = f"{tier_names[best_i]} (~{est_grams:.0f}g)"
            description = (
                f"Visual portion-scale probe identified {tier_names[best_i]} "
                f"({conf}% confidence) with {occupancy*100:.0f}% bowl/plate coverage."
            )

        return {
            "food_key": food_key,
            "serving_type": stype,
            "tier_name": tier_names[best_i],
            "serving_label": serving_label,
            "estimated_grams": float(est_grams),
            "unit_name": unit_name,
            "confidence": conf,
            "occupancy_pct": round(occupancy * 100.0, 1),
            "tier_probabilities": {t: round(p * 100.0, 1) for t, p in zip(tier_names, probs)},
            "description": description
        }

    def predict(
        self,
        image: Image.Image,
        top_k: int = 4
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
        """
        Executes the Modern Three-Tier Vision Pipeline:
        - Tier 1: Fine-tuned ConvNeXt-Tiny base dish classification (or SigLIP fallback).
        - Tier 2: Google SigLIP paired hypothesis probing for multi-label toppings.
        - Tier 3: Google SigLIP scale probing + spatial occupancy estimation.
        """
        prep_data = preprocess_food_image(image)
        rgb_img = image.convert("RGB")
        img_embeds = self._encode_image_siglip(rgb_img)

        with torch.no_grad():
            logit_scale = self.vlm_model.logit_scale.exp()

            # --- Tier 1: Base Dish Classification ---
            if self.convnext_model is not None:
                cx_tensor = self.convnext_transform(rgb_img).unsqueeze(0).to(self.device)
                cx_logits = self.convnext_model(cx_tensor)
                cx_probs = torch.softmax(cx_logits, dim=-1).squeeze(0)

                # Align ConvNeXt probabilities into self.food_keys order and blend with SigLIP.
                # If ConvNeXt was trained on a subset of classes, preserve SigLIP probability mass
                # on unseen classes so they are never crushed by missing ConvNeXt logits.
                sig_sims = (img_embeds @ self.base_text_embeds.T) * logit_scale
                sig_probs = sig_sims.softmax(dim=-1).squeeze(0)

                aligned_cx = torch.zeros_like(sig_probs)
                in_cx_mask = torch.zeros_like(sig_probs, dtype=torch.bool)
                cx_map = {name: idx for idx, name in enumerate(self.convnext_classes)}
                for i, k in enumerate(self.food_keys):
                    if k in cx_map:
                        aligned_cx[i] = cx_probs[cx_map[k]]
                        in_cx_mask[i] = True

                if in_cx_mask.all():
                    base_probs = 0.85 * aligned_cx + 0.15 * sig_probs
                else:
                    cx_mass = sig_probs[in_cx_mask].sum().clamp(min=1e-6)
                    base_probs = sig_probs.clone()
                    base_probs[in_cx_mask] = 0.85 * (aligned_cx[in_cx_mask] * cx_mass) + 0.15 * sig_probs[in_cx_mask]
                    base_probs = base_probs / base_probs.sum().clamp(min=1e-8)
            else:
                base_sims = (img_embeds @ self.base_text_embeds.T) * logit_scale
                base_probs = base_sims.softmax(dim=-1).squeeze(0)

            # --- Tier 2: SigLIP Multi-Label Topping Probing ---
            top_sims = (img_embeds @ self.topping_text_embeds.T) * logit_scale
            top_sims = top_sims.squeeze(0)

        top_probs, top_indices = torch.topk(base_probs, min(top_k, len(self.food_keys)))
        candidates = []
        for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist()):
            k = self.food_keys[idx]
            food_meta = FOOD_DATABASE.get(k, {
                "display_name": k.replace("_", " ").title(),
                "cuisine": "Global",
                "category": "Main",
                "healthy_alternative": ""
            })
            candidates.append({
                "food_key": k,
                "display_name": food_meta["display_name"],
                "cuisine": food_meta["cuisine"],
                "category": food_meta["category"],
                "confidence": round(prob * 100.0, 2),
                "healthy_alternative": food_meta.get("healthy_alternative", "")
            })

        top1 = candidates[0]

        detected_toppings = []
        dish_category = top1.get("category", "")
        for i, top_key in enumerate(self.topping_keys):
            pair_logits = top_sims[2 * i : 2 * i + 2]
            pair_probs = pair_logits.softmax(dim=0)
            p_pos = pair_probs[0].item() * 100.0

            top_meta = TOPPINGS_DATABASE[top_key]
            compat = top_meta.get("compatible_categories", [])
            is_compatible = (not compat) or any(
                c.lower() in dish_category.lower() or dish_category.lower() in c.lower()
                for c in compat
            )

            threshold = 50.0 if is_compatible else 80.0
            if p_pos >= threshold:
                detected_toppings.append({
                    "topping_key": top_key,
                    "display_name": top_meta["display_name"],
                    "unit": top_meta["unit"],
                    "calories": top_meta["calories"],
                    "confidence": round(p_pos, 1)
                })

        quantity_info = self.estimate_quantity(image, top1["food_key"], img_embeds=img_embeds)

        top1["detected_toppings"] = detected_toppings
        top1["quantity_info"] = quantity_info
        top1["active_backbone"] = self.active_backbone_name
        prep_data["quantity_info"] = quantity_info

        return top1, candidates, prep_data, detected_toppings, quantity_info


# Backward compatibility alias
FoodClassifierCNN = FoodClassifier


def load_food_classifier(model_path: str = None, device: torch.device = None) -> FoodClassifier:
    """
    Factory function to load the NutriVision modern food classifier.
    """
    convnext_pt = model_path or DEFAULT_CONVNEXT_PATH
    return FoodClassifier(convnext_path=convnext_pt, device=device)


def get_fallback_quantity_info(food_key: str) -> Dict[str, Any]:
    """
    Fallback quantity info dictionary ensuring all expected keys exist.
    """
    arch = get_serving_archetype(food_key)
    def_g = float(arch.get("default_portion_g", 250.0))
    stype = arch.get("serving_type", "continuous")
    tier_label = "1 Piece" if stype == "discrete" else "Regular Serving"
    unit_name = arch.get("unit_name", "serving")

    return {
        "food_key": food_key,
        "serving_type": stype,
        "tier_name": tier_label,
        "serving_label": f"{tier_label} (~{def_g:.0f}g)",
        "estimated_grams": def_g,
        "unit_name": unit_name,
        "confidence": 75.0,
        "occupancy_pct": 50.0,
        "tier_probabilities": {tier_label: 100.0},
        "description": f"Standard portion baseline of {def_g:.0f}g applied."
    }


def classify_food_image(
    model: Any,
    image: Image.Image,
    top_k: int = 4,
    device: torch.device = None
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Convenience wrapper function matching the Streamlit app interface.
    """
    if model is None or not hasattr(model, "quantity_text_embeds") or not hasattr(model, "estimate_quantity"):
        model = FoodClassifier(device=device)

    res = model.predict(image, top_k=top_k)
    if len(res) == 5:
        top1, cand, prep, top_toppings, q_info = res
        if not q_info or "serving_label" not in q_info:
            q_info = get_fallback_quantity_info(top1["food_key"])
        return top1, cand, prep, top_toppings, q_info
    elif len(res) == 4:
        top1, cand, prep, top_toppings = res
        q_info = top1.get("quantity_info", {})
        if not q_info or "serving_label" not in q_info:
            q_info = get_fallback_quantity_info(top1["food_key"])
        return top1, cand, prep, top_toppings, q_info
    else:
        top1, cand, prep = res[:3]
        q_info = get_fallback_quantity_info(top1["food_key"])
        return top1, cand, prep, top1.get("detected_toppings", []), q_info
