#!/usr/bin/env python3
"""
YOLOv11 training script — optimised for Apple Silicon (M-series / MPS).

Usage:
    python train_yolo11.py

Best weights are saved to:
    runs/gender_yolo11/weights/best.pt

To resume an interrupted run, set RESUME = True below.
"""

import torch
from pathlib import Path
from ultralytics import YOLO

# ═══════════════════════════════════ CONFIG ══════════════════════════════════

DATA_YAML = Path("C:/Users/gtx1070/Desktop/gender_data/combined_gender_dataset/data.yaml")

# Model size: n (nano) | s (small) | m (medium) | l (large) | x (xlarge)
# Recommendation for M3 Pro with 18 GB: yolo11s  |  36 GB: yolo11m
# Keep this pinned so training cannot silently drift to a different default model.
BASE_MODEL = "yolo11s.pt"

PROJECT  = Path("C:/Users/gtx1070/Desktop/gender_data/runs")
RUN_NAME = "gender_yolo11"

# ── Training ─────────────────────────────────────────────────────────────────
EPOCHS       = 50
IMG_SIZE     = 640
BATCH        = 20     # lower to 8 if you see "MPS out of memory" warnings
WORKERS      = 4      # dataloader workers; 4 is optimal for M3 Pro
DEVICE       = "mps"  # Apple Silicon GPU
AMP          = False  # Mixed precision — still experimental on MPS; try True if desired
PATIENCE     = 15     # early-stop after N epochs with no improvement

# ── Optimiser ────────────────────────────────────────────────────────────────
LR0          = 0.01    # initial learning rate
LRF          = 0.01    # final LR = LR0 × LRF  (cosine annealing)
MOMENTUM     = 0.937
WEIGHT_DECAY = 5e-4

# ── Resume ───────────────────────────────────────────────────────────────────
# Set to True to resume from the last checkpoint of the same RUN_NAME
RESUME = False

# ═════════════════════════════════════════════════════════════════════════════


def main() -> str:
    # ── Sanity checks ────────────────────────────────────────────────────────
    print(f"PyTorch version  : {torch.__version__}")
    print(f"MPS available    : {torch.backends.mps.is_available()}")
    print(f"Training device  : {DEVICE}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml not found at: {DATA_YAML}")

    # ── Load model ───────────────────────────────────────────────────────────
    if RESUME:
        last_ckpt = PROJECT / RUN_NAME / "weights" / "last.pt"
        if not last_ckpt.exists():
            raise FileNotFoundError(f"Cannot resume — no checkpoint at: {last_ckpt}")
        print(f"Resuming from    : {last_ckpt}")
        model = YOLO(str(last_ckpt))
    else:
        if BASE_MODEL != "yolo11s.pt":
            raise ValueError(f"BASE_MODEL must be 'yolo11s.pt', got: {BASE_MODEL}")
        model = YOLO(BASE_MODEL)

    # ── Train ────────────────────────────────────────────────────────────────
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        project=str(PROJECT),
        name=RUN_NAME,
        amp=AMP,
        patience=PATIENCE,
        lr0=LR0,
        lrf=LRF,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        # Augmentations tuned for person / gender detection
        fliplr=0.5,     # horizontal flip — safe for person detection
        flipud=0.0,     # vertical flip — not realistic for persons
        mosaic=1.0,     # mosaic augmentation — helps with crowded scenes
        mixup=0.1,      # mild mixup
        copy_paste=0.0, # off — not suited for gender bounding boxes
        # Checkpointing / logging
        max_det=100,     # cap detections per image; reduces NMS time on dense predictions
        save=True,
        save_period=10,  # save checkpoint every N epochs (in addition to best/last)
        val=True,
        plots=True,
        verbose=True,
        resume=RESUME,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete.")
    print(f"  Best weights : {best_pt}")
    print(f"  Run dir      : {results.save_dir}")

    # ── Final validation ─────────────────────────────────────────────────────
    print("\nRunning final validation with best weights...")
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(
        data=str(DATA_YAML),
        device=DEVICE,
        imgsz=IMG_SIZE,
        max_det=100,
        verbose=True,
    )
    print(f"\n  Precision   : {metrics.box.mp:.4f}")
    print(f"  Recall      : {metrics.box.mr:.4f}")
    print(f"  mAP@0.5     : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:95  : {metrics.box.map:.4f}")

    return str(best_pt)


if __name__ == "__main__":
    main()
