#!/usr/bin/env python3
"""
Combine all YOLOv11 gender detection datasets into one unified dataset.
Each source file is prefixed with a dataset index to prevent name collisions.
Output: C:/Users/gtx1070/Desktop/gender_data/combined_gender_dataset/
"""

import os
import shutil
from pathlib import Path

BASE_DIR = Path("C:/Users/gtx1070/Desktop/gender_data")
OUTPUT_DIR = BASE_DIR / "combined_gender_dataset"

SPLITS = ["train", "valid", "test"]

# Discover all dataset directories (skip the output dir and this script)
SKIP = {"combined_gender_dataset"}
datasets = sorted(
    [d for d in BASE_DIR.iterdir() if d.is_dir() and d.name not in SKIP],
    key=lambda d: d.name,
)

print(f"Found {len(datasets)} datasets:")
for i, d in enumerate(datasets):
    print(f"  [{i:02d}] {d.name}")

# Create output directory structure
for split in SPLITS:
    (OUTPUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

counters = {split: 0 for split in SPLITS}
skipped = 0

for ds_idx, ds_path in enumerate(datasets):
    prefix = f"ds{ds_idx:02d}_"

    for split in SPLITS:
        img_dir = ds_path / split / "images"
        lbl_dir = ds_path / split / "labels"

        if not img_dir.exists():
            continue

        image_files = sorted(img_dir.glob("*"))
        for img_path in image_files:
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue

            # Corresponding label file
            lbl_path = lbl_dir / (img_path.stem + ".txt")

            dst_img = OUTPUT_DIR / split / "images" / (prefix + img_path.name)
            dst_lbl = OUTPUT_DIR / split / "labels" / (prefix + img_path.stem + ".txt")

            # Copy image
            shutil.copy2(img_path, dst_img)

            # Copy label if it exists; otherwise create empty label file
            if lbl_path.exists():
                shutil.copy2(lbl_path, dst_lbl)
            else:
                dst_lbl.touch()
                skipped += 1

            counters[split] += 1

    print(f"  [{ds_idx:02d}] Done: {ds_path.name}")

# Write combined data.yaml
yaml_content = f"""\
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 2
names: ['male', 'female']

# Combined from {len(datasets)} source datasets
# train : {counters['train']}
# valid : {counters['valid']}
# test  : {counters['test']}
# total : {sum(counters.values())}
"""

(OUTPUT_DIR / "data.yaml").write_text(yaml_content)

print("\n=== Done ===")
print(f"Output directory : {OUTPUT_DIR}")
print(f"Train images     : {counters['train']}")
print(f"Valid images     : {counters['valid']}")
print(f"Test  images     : {counters['test']}")
print(f"Total images     : {sum(counters.values())}")
if skipped:
    print(f"Missing labels   : {skipped} (empty .txt created)")
