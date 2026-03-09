#!/usr/bin/env python3
"""
Cleanlab label-quality pipeline for the combined gender detection dataset.

Algorithm — Confident Learning for Object Detection:
  1. Split all training images into K folds.
  2. For each fold:
       - Train a fast YOLOv11-nano on the OTHER K-1 folds.
       - Run inference on the HELD-OUT fold (out-of-fold / OOF predictions).
  3. Aggregate OOF predictions across all folds (every training image gets
     a prediction from a model that never trained on it — no data leakage).
  4. Feed ground-truth labels + OOF predictions into Cleanlab to find
     likely annotation errors.
  5. Export a ranked CSV: lowest quality_score = most likely mislabelled.

Re-runs are fast: OOF predictions are cached to disk.
Delete  cleanlab_work/oof_predictions.pkl  to force a full re-run.

Requirements:
    pip install "ultralytics>=8.3" "cleanlab[object-detection]" scikit-learn pandas numpy

Usage:
    python cleanlab_pipeline.py
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from ultralytics import YOLO

# ═══════════════════════════════════ CONFIG ══════════════════════════════════

DATASET_DIR = Path("/Users/titan/Desktop/gender_data/combined_gender_dataset")
WORK_DIR    = Path("/Users/titan/Desktop/gender_data/cleanlab_work")    # temp files
OUTPUT_DIR  = Path("/Users/titan/Desktop/gender_data/cleanlab_results")  # final CSV

# K-fold settings
N_FOLDS     = 5
EPOCHS_FOLD = 15   # fewer epochs per fold is fine; goal is OOF predictions, not SOTA

# Inference / model
BATCH       = 16
IMG_SIZE    = 640
DEVICE      = "mps"        # Apple Silicon GPU
BASE_MODEL  = "yolo11n.pt" # nano — fastest; accuracy is secondary here
CONF_THRESH = 0.001        # keep very low so Cleanlab sees weak/soft predictions
IOU_THRESH  = 0.6
CHUNK_SIZE  = 64           # images per predict() call (controls peak memory)

# Dataset
NUM_CLASSES = 2
CLASS_NAMES = ["male", "female"]

# ═════════════════════════════════════════════════════════════════════════════


# ─────────────────────────── label helpers ───────────────────────────────────

def xywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> tuple:
    """Convert YOLO normalised cx,cy,w,h → normalised x1,y1,x2,y2."""
    return (
        max(0.0, cx - w / 2),
        max(0.0, cy - h / 2),
        min(1.0, cx + w / 2),
        min(1.0, cy + h / 2),
    )


def load_yolo_label(label_path: Path):
    """
    Parse a YOLO .txt label file.

    Returns:
        bboxes  : np.ndarray  shape (M, 4)  normalised xyxy
        classes : np.ndarray  shape (M,)    integer class ids
    """
    bboxes, classes = [], []
    if label_path.exists() and label_path.stat().st_size > 0:
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
            bboxes.append(xywh_to_xyxy(cx, cy, w, h))
            classes.append(cls)
    bboxes_arr  = np.array(bboxes,   dtype=np.float32) if bboxes  else np.zeros((0, 4), dtype=np.float32)
    classes_arr = np.array(classes,  dtype=int)         if classes else np.zeros((0,),   dtype=int)
    return bboxes_arr, classes_arr


# ─────────────────────────── file utilities ──────────────────────────────────

def write_image_list(paths, out_path: Path):
    """Write one absolute image path per line to a text file."""
    out_path.write_text("\n".join(str(p) for p in paths) + "\n")


def make_fold_yaml(train_txt: Path, val_txt: Path, out_path: Path):
    """
    Write a minimal data.yaml for one fold.
    train/val point to text files that list image paths line-by-line.
    """
    out_path.write_text(
        f"train: {train_txt}\n"
        f"val:   {val_txt}\n\n"
        f"nc: {NUM_CLASSES}\n"
        f"names: {CLASS_NAMES}\n"
    )


# ─────────────────────────── inference helper ────────────────────────────────

def predict_images(model: YOLO, image_paths: list) -> dict:
    """
    Run inference on a list of image paths in memory-safe chunks.

    Returns:
        dict mapping  image_stem -> np.ndarray of shape (K, 6)
        where each row is  [x1, y1, x2, y2, confidence, class_id]  (normalised).
    """
    predictions = {}
    for i in range(0, len(image_paths), CHUNK_SIZE):
        chunk = image_paths[i : i + CHUNK_SIZE]
        results = model.predict(
            source=[str(p) for p in chunk],
            device=DEVICE,
            imgsz=IMG_SIZE,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            save=False,
            verbose=False,
        )
        for result in results:
            stem  = Path(result.path).stem
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                xyxyn = boxes.xyxyn.cpu().numpy().astype(np.float32)
                conf  = boxes.conf.cpu().numpy().astype(np.float32).reshape(-1, 1)
                cls   = boxes.cls.cpu().numpy().astype(np.float32).reshape(-1, 1)
                preds = np.hstack([xyxyn, conf, cls])
            else:
                preds = np.zeros((0, 6), dtype=np.float32)
            predictions[stem] = preds
    return predictions


# ─────────────────────────── k-fold OOF training ─────────────────────────────

def run_kfold_oof(train_images: np.ndarray) -> dict:
    """
    Train K YOLOv11-nano models (one per fold), collect out-of-fold predictions.

    Returns:
        dict mapping  image_stem -> pred_array  for every training image.
    """
    oof_preds = {}
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(train_images)):
        print(f"\n{'─' * 60}")
        print(f"  Fold {fold_idx + 1} / {N_FOLDS}   "
              f"train={len(tr_idx)}  val={len(val_idx)}")
        print(f"{'─' * 60}")

        fold_dir = WORK_DIR / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_txt = fold_dir / "train.txt"
        val_txt   = fold_dir / "val.txt"
        yaml_path = fold_dir / "fold.yaml"

        write_image_list(train_images[tr_idx],  train_txt)
        write_image_list(train_images[val_idx], val_txt)
        make_fold_yaml(train_txt, val_txt, yaml_path)

        # ── Train on K-1 folds, validate on held-out fold ────────────────
        model = YOLO(BASE_MODEL)
        model.train(
            data=str(yaml_path),
            epochs=EPOCHS_FOLD,
            imgsz=IMG_SIZE,
            batch=BATCH,
            device=DEVICE,
            workers=4,
            project=str(WORK_DIR / "runs"),
            name=f"fold_{fold_idx}",
            amp=False,
            patience=5,
            lr0=0.01,
            save=True,
            val=True,   # validates on held-out fold → saves best.pt
            plots=False,
            verbose=False,
        )

        # ── Predict on held-out fold with the best checkpoint ────────────
        best_weights = WORK_DIR / "runs" / f"fold_{fold_idx}" / "weights" / "best.pt"
        predictor    = YOLO(str(best_weights))

        val_paths = [Path(str(p)) for p in train_images[val_idx]]
        print(f"  Predicting on {len(val_paths)} held-out images...")
        fold_preds = predict_images(predictor, val_paths)
        oof_preds.update(fold_preds)
        print(f"  Collected {len(fold_preds)} OOF predictions")

    return oof_preds


# ─────────────────────────── main ────────────────────────────────────────────

def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Collect training images ────────────────────────────────────────
    print("Scanning training images...")
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    train_img_dir = DATASET_DIR / "train" / "images"
    train_images  = np.array(
        sorted([p for p in train_img_dir.glob("*") if p.suffix.lower() in IMG_EXTS])
    )
    print(f"  Found {len(train_images)} training images")

    # ── 2. K-fold OOF (cached after first run) ────────────────────────────
    cache_path = WORK_DIR / "oof_predictions.pkl"

    if cache_path.exists():
        print(f"\nLoading cached OOF predictions from:\n  {cache_path}")
        with open(cache_path, "rb") as f:
            oof_preds = pickle.load(f)
        print(f"  Loaded predictions for {len(oof_preds)} images")
    else:
        print(f"\nStarting {N_FOLDS}-fold OOF training "
              f"({N_FOLDS} × {EPOCHS_FOLD} epochs)...")
        oof_preds = run_kfold_oof(train_images)
        with open(cache_path, "wb") as f:
            pickle.dump(oof_preds, f)
        print(f"\nOOF predictions cached to:\n  {cache_path}")

    # ── 3. Build Cleanlab inputs ──────────────────────────────────────────
    print("\nBuilding Cleanlab inputs...")
    labels_dir   = DATASET_DIR / "train" / "labels"
    labels_list  = []   # ground-truth annotations
    preds_list   = []   # OOF model predictions
    paths_list   = []   # image paths (for the output CSV)
    skipped      = 0

    for img_path in train_images:
        img_path = Path(str(img_path))
        stem     = img_path.stem

        # Skip images without OOF predictions (fold mis-alignment edge case)
        if stem not in oof_preds:
            skipped += 1
            continue

        bboxes, classes = load_yolo_label(labels_dir / (stem + ".txt"))

        # Cleanlab object detection requires at least one ground-truth box
        if len(classes) == 0:
            skipped += 1
            continue

        labels_list.append({"bboxes": bboxes, "labels": classes})
        preds_list.append(oof_preds[stem])
        paths_list.append(str(img_path))

    print(f"  Prepared {len(labels_list)} images  "
          f"({skipped} skipped — missing OOF or no annotations)")

    # ── 4. Run Cleanlab ───────────────────────────────────────────────────
    print("\nRunning Cleanlab label quality analysis...")

    # Import here so the rest of the script works without cleanlab installed
    from cleanlab.object_detection.filter import find_label_issues
    from cleanlab.object_detection.rank   import get_label_quality_scores

    # Per-image quality score: 0.0 (terrible) → 1.0 (clean)
    print("  Computing per-image label quality scores...")
    scores = get_label_quality_scores(labels_list, preds_list)

    # Indices of images with likely label issues, ranked by confidence
    print("  Identifying label issues...")
    issue_indices = find_label_issues(
        labels_list,
        preds_list,
        return_indices_ranked_by="confidence",
    )
    issue_set = set(issue_indices.tolist() if hasattr(issue_indices, "tolist") else issue_indices)

    print(f"  Flagged {len(issue_set)} potential label issues")

    # ── 5. Save results ───────────────────────────────────────────────────
    scores_arr = np.array(scores)
    sorted_idx = np.argsort(scores_arr)  # ascending: index 0 = worst quality

    rows = []
    for rank, idx in enumerate(sorted_idx):
        rows.append({
            "rank":          rank + 1,
            "quality_score": round(float(scores_arr[idx]), 6),
            "flagged":       idx in issue_set,
            "image_path":    paths_list[idx],
        })

    df = pd.DataFrame(rows)

    # Full ranked list
    csv_path = OUTPUT_DIR / "label_issues.csv"
    df.to_csv(csv_path, index=False)

    # Separate CSV with only flagged images, sorted by score
    flagged_df = df[df["flagged"]].reset_index(drop=True)
    flagged_csv = OUTPUT_DIR / "flagged_only.csv"
    flagged_df.to_csv(flagged_csv, index=False)

    # ── 6. Print summary ──────────────────────────────────────────────────
    print(f"\n{'═' * 60}")
    print(f"  CLEANLAB RESULTS SUMMARY")
    print(f"{'═' * 60}")
    print(f"  Total images analysed  : {len(df)}")
    print(f"  Flagged label issues   : {len(flagged_df)}  "
          f"({100 * len(flagged_df) / max(len(df), 1):.1f}% of training set)")
    print(f"\n  Top 25 most suspicious images (lowest quality score):")
    print(df.head(25)[["rank", "quality_score", "image_path"]].to_string(index=False))
    print(f"\n  Output files:")
    print(f"    All images ranked  : {csv_path}")
    print(f"    Flagged only       : {flagged_csv}")
    print(f"\n  Next steps:")
    print(f"    1. Open flagged_only.csv and sort by quality_score ascending.")
    print(f"    2. Review images at the top (score < 0.3 are high priority).")
    print(f"    3. Fix or delete bad annotations, then retrain.")


if __name__ == "__main__":
    main()
