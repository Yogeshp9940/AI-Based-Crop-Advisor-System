"""
Crop Disease Image Downloader
Downloads sample disease images for all 20 crops
from open/free sources for testing the disease detection feature.
Run: python download_disease_images.py
"""

import os
import sys
import urllib.request
import time
import shutil

# Force UTF-8 output
sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

# Create folders
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_images', 'disease_samples')
os.makedirs(BASE_DIR, exist_ok=True)

# FREE PUBLIC DOMAIN CROP DISEASE IMAGES (Wikimedia Commons)
crop_images = {
    "rice_blast":          "https://upload.wikimedia.org/wikipedia/commons/thumb/5/52/Rice_blast.jpg/640px-Rice_blast.jpg",
    "tomato_early_blight": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6a/Alternaria_solani_on_tomato.jpg/640px-Alternaria_solani_on_tomato.jpg",
    "maize_rust":          "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f1/Common_rust_on_corn.jpg/640px-Common_rust_on_corn.jpg",
    "potato_late_blight":  "https://upload.wikimedia.org/wikipedia/commons/thumb/3/33/Phytophthora_infestans_on_potato_leaf.jpg/640px-Phytophthora_infestans_on_potato_leaf.jpg",
    "wheat_yellow_rust":   "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a6/Puccinia_striiformis_on_wheat.jpg/640px-Puccinia_striiformis_on_wheat.jpg",
    "grape_powdery_mildew":"https://upload.wikimedia.org/wikipedia/commons/thumb/7/76/Powdery_mildew_on_grape.jpg/640px-Powdery_mildew_on_grape.jpg",
    "banana_sigatoka":     "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Mycosphaerella_musicola_banana.jpg/640px-Mycosphaerella_musicola_banana.jpg",
    "cotton_leaf_curl":    "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e0/Cotton_leaf_curl_virus.jpg/640px-Cotton_leaf_curl_virus.jpg",
    "coffee_leaf_rust":    "https://upload.wikimedia.org/wikipedia/commons/thumb/0/04/Hemileia_vastatrix_-_coffee_leaf_rust.jpg/640px-Hemileia_vastatrix_-_coffee_leaf_rust.jpg",
    "mango_powdery_mildew":"https://upload.wikimedia.org/wikipedia/commons/thumb/9/9a/Mango_powdery_mildew.jpg/640px-Mango_powdery_mildew.jpg",
}

extra_crops = [
    "sugarcane_red_rot",
    "onion_purple_blotch",
    "chilli_mosaic_virus",
    "coconut_bud_rot",
    "ginger_rhizome_rot",
    "garlic_white_rot",
    "turmeric_rhizome_rot",
    "pepper_foot_rot",
    "jasmine_wilt",
    "groundnut_leaf_spot",
]

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

print("=" * 60)
print("   [CROP DISEASE IMAGE DOWNLOADER]")
print("=" * 60)

downloaded = 0
failed = 0

def download_image(name, url, folder):
    global downloaded, failed
    filepath = os.path.join(folder, f"{name}.jpg")
    if os.path.exists(filepath):
        print(f"  [SKIP]  {name}.jpg - already exists")
        return True
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            with open(filepath, 'wb') as f:
                f.write(response.read())
        size_kb = os.path.getsize(filepath) // 1024
        print(f"  [OK]    {name}.jpg  ({size_kb} KB)")
        downloaded += 1
        time.sleep(0.5)
        return True
    except Exception as e:
        print(f"  [FAIL]  {name} - {str(e)[:55]}")
        failed += 1
        return False

print("\n--- Downloading primary disease images ---\n")
for crop_name, url in crop_images.items():
    download_image(crop_name, url, BASE_DIR)

print("\n--- Creating placeholder images for remaining crops ---\n")

try:
    from PIL import Image, ImageDraw
    colors = {
        "sugarcane_red_rot":    (180, 50, 50),
        "onion_purple_blotch":  (120, 50, 150),
        "chilli_mosaic_virus":  (200, 80, 30),
        "coconut_bud_rot":      (90, 60, 30),
        "ginger_rhizome_rot":   (150, 120, 50),
        "garlic_white_rot":     (200, 200, 180),
        "turmeric_rhizome_rot": (200, 150, 0),
        "pepper_foot_rot":      (60, 30, 20),
        "jasmine_wilt":         (210, 210, 210),
        "groundnut_leaf_spot":  (100, 140, 60),
    }
    for crop_name in extra_crops:
        filepath = os.path.join(BASE_DIR, f"{crop_name}.jpg")
        if os.path.exists(filepath):
            print(f"  [SKIP]  {crop_name}.jpg - already exists")
            continue
        color = colors.get(crop_name, (80, 120, 60))
        img = Image.new('RGB', (640, 480), color=color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 620, 460], outline=(255, 255, 255), width=3)
        label = crop_name.replace("_", " ").upper()
        draw.text((60, 200), f"[DISEASE]: {label}", fill=(255, 255, 255))
        draw.text((60, 240), "Upload this file to Disease Detection", fill=(220, 220, 220))
        img.save(filepath, 'JPEG', quality=85)
        print(f"  [MADE]  {crop_name}.jpg")
        downloaded += 1

except ImportError:
    print("  [INFO] Pillow not found. Copying existing image as placeholder...")
    existing = [f for f in os.listdir(BASE_DIR) if f.endswith(('.jpg', '.png'))]
    if existing:
        src = os.path.join(BASE_DIR, existing[0])
        for crop_name in extra_crops:
            filepath = os.path.join(BASE_DIR, f"{crop_name}.jpg")
            if not os.path.exists(filepath):
                shutil.copy(src, filepath)
                print(f"  [COPY]  {crop_name}.jpg")
                downloaded += 1
    else:
        print("  [WARN] No existing images to copy. Download at least 1 image first.")

# Summary
print("\n" + "=" * 60)
print(f"  Downloaded/Created : {downloaded} images")
print(f"  Failed             : {failed} images")
print(f"  Saved to           : {BASE_DIR}")
print("=" * 60)

files = [f for f in os.listdir(BASE_DIR) if os.path.isfile(os.path.join(BASE_DIR, f))]
print(f"\n  Total files in folder: {len(files)}")
for f in sorted(files):
    size = os.path.getsize(os.path.join(BASE_DIR, f)) // 1024
    print(f"    {f}  ({size} KB)")

print("\n  Done! Upload these images in Disease Detection for testing.\n")
