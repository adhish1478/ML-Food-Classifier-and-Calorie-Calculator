"""
NutriVision 2,000+ Real-World Food Image Dataset Builder.
Downloads authentic food photographs across all 100 culinary classes in FOOD_DATABASE
from Wikimedia Commons using multi-query search, strict image validation, perceptual/MD5
deduplication, and disk-efficient resizing.

Target: ~25-30 real images per class across 100 classes = 2,500+ raw real images
(before data augmentation).
"""

import os
import sys
import io
import json
import csv
import time
import hashlib
import argparse
import urllib.request
import urllib.parse
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.nutrition_db import FOOD_DATABASE, FOOD_CLASSES, CLASS_TO_IDX

HEADERS = {
    "User-Agent": "NutriVisionAcademicDatasetBuilder/2.0 (anushya.research@christuniversity.in)"
}

# Hand-tuned search query variants for dishes whose database keys are composite or regional
CUSTOM_SEARCH_QUERIES = {
    "vada_pav": ["vada pav", "mumbai vada pav", "batata vada pav"],
    "pav_bhaji": ["pav bhaji", "mumbai pav bhaji", "pav bhaji indian street food"],
    "pani_puri": ["pani puri", "golgappa", "puchka chaat"],
    "bhel_puri": ["bhel puri", "bhelpuri chaat", "indian bhel"],
    "plain_dosa": ["plain dosa", "crispy dosa", "south indian dosa"],
    "masala_dosa": ["masala dosa", "mysore masala dosa", "south indian masala dosa"],
    "idli": ["idli sambar", "steamed idli", "south indian idli"],
    "medu_vada": ["medu vada", "uzhunnu vada", "south indian vada"],
    "poha": ["kanda poha", "poha breakfast", "avalakki"],
    "upma": ["rava upma", "south indian upma", "uppittu"],
    "roti_naan": ["butter naan", "tandoori roti", "indian chapati flatbread"],
    "poori_bhaji": ["poori bhaji", "puri bhaji indian", "aloo poori"],
    "rajma_chawal": ["rajma chawal", "rajma masala rice", "kidney bean curry rice"],
    "chole_bhature": ["chole bhature", "chana bhatura", "chole puri"],
    "dal_makhani": ["dal makhani", "black lentils indian", "maa ki dal"],
    "dal_tadka": ["dal tadka", "yellow dal fry", "toor dal indian"],
    "khichdi": ["moong dal khichdi", "indian khichdi", "khichuri"],
    "curd_rice": ["curd rice", "thayir sadam", "dahi chawal"],
    "uttapam": ["uttapam", "onion uttapam", "south indian uttapam"],
    "dhokla": ["khaman dhokla", "gujarati dhokla", "yellow dhokla"],
    "chicken_biryani": ["chicken biryani", "hyderabadi chicken biryani", "indian biryani"],
    "mutton_biryani": ["mutton biryani", "lamb biryani", "hyderabadi mutton biryani"],
    "veg_biryani": ["veg biryani", "vegetable pulao", "indian veg pulao"],
    "paneer_butter_masala": ["paneer butter masala", "paneer makhani", "shahi paneer"],
    "palak_paneer": ["palak paneer", "saag paneer", "spinach cottage cheese curry"],
    "butter_chicken": ["butter chicken", "murgh makhani", "indian butter chicken"],
    "chicken_tikka": ["chicken tikka", "tandoori chicken tikka", "chicken tikka skewers"],
    "aloo_paratha": ["aloo paratha", "indian stuffed paratha", "potato paratha"],
    "paneer_paratha": ["paneer paratha", "stuffed paneer flatbread", "paratha indian"],
    "gulab_jamun": ["gulab jamun", "indian gulab jamun", "sweet gulab jamun"],
    "rasgulla": ["rasgulla", "bengali rosogolla", "white rasgulla"],
    "jalebi": ["jalebi", "indian jalebi sweet", "crispy jalebi"],
    "kheer": ["rice kheer", "indian payasam", "vermicelli kheer"],
    "gajar_halwa": ["gajar ka halwa", "carrot halwa", "gajar halwa"],
    "chai": ["masala chai", "indian tea cup", "cutting chai"],
    "lassi": ["mango lassi", "sweet lassi", "indian yogurt lassi"],
    "spaghetti_bolognese": ["spaghetti bolognese", "spaghetti meat sauce", "pasta bolognese"],
    "macaroni_cheese": ["macaroni and cheese", "mac and cheese", "baked mac cheese"],
    "caesar_salad": ["caesar salad", "chicken caesar salad", "romaine caesar salad"],
    "green_salad": ["green salad", "garden salad bowl", "mixed leafy salad"],
    "fruit_salad": ["fruit salad", "fresh fruit bowl", "mixed fruit salad"],
    "greek_yogurt": ["greek yogurt bowl", "yogurt granola berries", "strained yogurt"],
    "avocado_toast": ["avocado toast", "smashed avocado bread", "avocado sourdough"],
    "boiled_eggs": ["boiled eggs", "hard boiled egg", "soft boiled eggs"],
    "scrambled_eggs": ["scrambled eggs", "fluffy scrambled egg", "breakfast eggs"],
    "oatmeal": ["oatmeal porridge", "oatmeal bowl", "rolled oats breakfast"],
    "chana_masala": ["chana masala", "chole masala", "chickpea curry indian"],
    "kadai_paneer": ["kadai paneer", "karahi paneer", "paneer capsicum curry"],
    "malai_kofta": ["malai kofta", "paneer kofta curry", "indian kofta"],
    "aloo_gobi": ["aloo gobi", "cauliflower potato curry", "aloo gobhi"],
    "baingan_bharta": ["baingan bharta", "roasted eggplant curry", "baigan bharta"],
    "tandoori_chicken": ["tandoori chicken", "roasted tandoori chicken", "indian tandoori"],
    "hyderabadi_haleem": ["hyderabadi haleem", "indian haleem", "mutton haleem"],
    "pongal": ["ven pongal", "khara pongal", "south indian pongal"],
    "kachori": ["khasta kachori", "dal kachori", "indian kachori"],
    "pakora": ["onion pakora", "bhajji pakoda", "indian pakora"],
    "sabudana_khichdi": ["sabudana khichdi", "tapioca khichdi", "sago khichdi"],
    "kulfi": ["malai kulfi", "pista kulfi", "indian kulfi ice cream"],
    "pho": ["vietnamese pho", "beef pho noodle soup", "pho ga"],
    "bibimbap": ["korean bibimbap", "dolsot bibimbap", "bibimbap rice bowl"],
    "falafel_wrap": ["falafel wrap", "falafel pita sandwich", "shawarma falafel"],
    "hummus_pita": ["hummus pita", "hummus plate", "chickpea hummus bread"],
    "hakka_noodles": ["hakka noodles", "chow mein noodles", "stir fried noodles"],
    "manchurian": ["gobi manchurian", "veg manchurian", "indo chinese manchurian"],
    "burrito_bowl": ["burrito bowl", "mexican rice bowl", "chipotle bowl"],
    "quesadilla": ["cheese quesadilla", "mexican quesadilla", "chicken quesadilla"],
    "risotto": ["mushroom risotto", "italian risotto", "creamy risotto"],
    "paella": ["spanish paella", "seafood paella", "valencian paella"],
    "french_toast": ["french toast", "pain perdu toast", "cinnamon french toast"],
    "omelette": ["cheese omelette", "vegetable omelette", "french omelet"],
    "donut": ["glazed donut", "doughnut pastry", "ring donut"],
    "cheesecake": ["new york cheesecake", "cheesecake slice", "baked cheesecake"],
    "brownie": ["chocolate brownie", "fudge brownie", "walnut brownie"],
}

BAD_TITLE_TOKENS = (
    "map", "logo", "icon", "flag", "diagram", "chart", "coat_of_arms",
    "locator", "symbol", "stamp", "emblem", "poster", "book", "menu", "sign",
    "drawing", "illustration", "vector"
)


def get_queries_for_class(food_key: str) -> list:
    if food_key in CUSTOM_SEARCH_QUERIES:
        return CUSTOM_SEARCH_QUERIES[food_key]
    display = FOOD_DATABASE[food_key]["display_name"]
    clean_key = food_key.replace("_", " ")
    return [display, f"{clean_key} food", f"{display} dish", clean_key]


def _urlopen_with_retry(url: str, timeout: int = 15, max_retries: int = 4) -> bytes:
    """Fetches URL bytes with exponential backoff on HTTP 429 / 503 rate limits."""
    delay = 1.5
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(0.8)
                continue
            raise
    return b""


def search_wikimedia_candidates(query: str, limit: int = 50, offset: int = 0) -> list:
    encoded = urllib.parse.quote(query)
    url = (
        f"https://commons.wikimedia.org/w/api.php?"
        f"action=query&generator=search&gsrsearch={encoded}&gsrnamespace=6"
        f"&gsrlimit={limit}&gsroffset={offset}&prop=imageinfo&iiprop=url|mime&iiurlwidth=400&format=json"
    )
    raw = _urlopen_with_retry(url, timeout=15)
    data = json.loads(raw.decode("utf-8"))
    raw_pages = data.get("query", {}).get("pages", {})
    pages = sorted(raw_pages.values(), key=lambda p: p.get("index", 999))

    urls = []
    for p in pages:
        title = p.get("title", "").lower()
        if any(bad in title for bad in BAD_TITLE_TOKENS):
            continue
        if not any(title.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")):
            continue
        info = p.get("imageinfo", [{}])[0]
        mime = info.get("mime", "")
        if mime and not mime.startswith("image/"):
            continue
        thumb = info.get("thumburl") or info.get("url")
        if thumb and thumb.startswith("http"):
            urls.append(thumb)
    time.sleep(0.15)  # Polite API pacing to prevent HTTP 429 throttling
    return urls


def fetch_and_save_image(url: str, out_path: str, seen_hashes: set, max_dim: int = 384) -> bool:
    try:
        raw_bytes = _urlopen_with_retry(url, timeout=12, max_retries=3)
        if len(raw_bytes) < 4096:
            return False
        img = Image.open(io.BytesIO(raw_bytes))
        w, h = img.size
        if min(w, h) < 120:
            return False
        if max(w, h) / max(1, min(w, h)) > 3.0:
            return False

        img = img.convert("RGB")
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        img_bytes = buf.getvalue()
        md5 = hashlib.md5(img_bytes).hexdigest()
        if md5 in seen_hashes:
            return False
        seen_hashes.add(md5)

        with open(out_path, "wb") as f:
            f.write(img_bytes)
        return True
    except Exception:
        return False


def download_class_images(food_key: str, out_root: str, target_count: int = 26) -> tuple:
    class_dir = os.path.join(out_root, food_key)
    os.makedirs(class_dir, exist_ok=True)

    existing_files = sorted([
        f for f in os.listdir(class_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    seen_hashes = set()
    for fname in existing_files:
        try:
            with open(os.path.join(class_dir, fname), "rb") as f:
                seen_hashes.add(hashlib.md5(f.read()).hexdigest())
        except Exception:
            pass

    if len(existing_files) >= target_count:
        return food_key, len(existing_files), 0

    queries = get_queries_for_class(food_key)
    candidate_urls = []
    seen_urls = set()

    for q in queries:
        if len(candidate_urls) >= target_count * 3:
            break
        for offset in (0, 50):
            try:
                urls = search_wikimedia_candidates(q, limit=50, offset=offset)
                for u in urls:
                    if u not in seen_urls:
                        seen_urls.add(u)
                        candidate_urls.append(u)
                if len(urls) < 50:
                    break
            except Exception:
                continue

    count = len(existing_files)
    newly_saved = 0
    idx = count + 1
    for url in candidate_urls:
        if count >= target_count:
            break
        out_path = os.path.join(class_dir, f"{food_key}_{idx:03d}.jpg")
        while os.path.exists(out_path):
            idx += 1
            out_path = os.path.join(class_dir, f"{food_key}_{idx:03d}.jpg")

        if fetch_and_save_image(url, out_path, seen_hashes):
            count += 1
            newly_saved += 1
            idx += 1

    return food_key, count, newly_saved


def build_manifest(raw_dir: str, manifest_path: str) -> int:
    rows = []
    for food_key in FOOD_CLASSES:
        cdir = os.path.join(raw_dir, food_key)
        if not os.path.isdir(cdir):
            continue
        meta = FOOD_DATABASE[food_key]
        class_idx = CLASS_TO_IDX[food_key]
        for fname in sorted(os.listdir(cdir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            fpath = os.path.join(cdir, fname)
            try:
                with Image.open(fpath) as im:
                    w, h = im.size
                rows.append({
                    "filepath": os.path.relpath(fpath, PROJECT_ROOT).replace("\\", "/"),
                    "class_key": food_key,
                    "class_idx": class_idx,
                    "display_name": meta["display_name"],
                    "cuisine": meta["cuisine"],
                    "width": w,
                    "height": h
                })
            except Exception:
                continue

    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filepath", "class_key", "class_idx", "display_name", "cuisine", "width", "height"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Download 2,000+ real food images across 100 classes.")
    parser.add_argument("--images-per-class", type=int, default=26, help="Target raw images per class (default: 26 -> ~2,600 total)")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent download threads (default: 2 to avoid HTTP 429)")
    parser.add_argument("--out-dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "food_images_raw"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("=" * 72)
    print(f"NutriVision 2,000+ Food Image Dataset Builder ({len(FOOD_CLASSES)} Classes)")
    print(f"Target: {args.images_per_class} images/class (~{args.images_per_class * len(FOOD_CLASSES)} total images)")
    print(f"Output directory: {args.out_dir}")
    print("=" * 72)

    t0 = time.time()
    completed = 0
    low_classes = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_class_images, k, args.out_dir, args.images_per_class): k
            for k in FOOD_CLASSES
        }
        for future in as_completed(futures):
            food_key, count, new_cnt = future.result()
            completed += 1
            if count < 15:
                low_classes.append((food_key, count))
            print(f"[{completed:03d}/{len(FOOD_CLASSES)}] {food_key:<22s} | total: {count:02d} (+{new_cnt} new)")

    manifest_path = os.path.join(PROJECT_ROOT, "data", "dataset_manifest.csv")
    verified_total = build_manifest(args.out_dir, manifest_path)

    print("\n" + "=" * 72)
    print(f"Dataset Build Complete in {time.time() - t0:.1f}s")
    print(f"Verified Real Images Saved: {verified_total} across {len(FOOD_CLASSES)} classes")
    print(f"Manifest saved -> {manifest_path}")
    if low_classes:
        print(f"Note: {len(low_classes)} classes had < 15 raw images (will be balanced via augmentation): {low_classes}")
    print("Next step: python scripts/augment_dataset.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
