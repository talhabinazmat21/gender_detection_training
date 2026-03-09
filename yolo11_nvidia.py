#!/usr/bin/env python3
"""
YOLOv11 training script — optimised for NVIDIA GPU (CUDA).

Usage:
    python yolo11_nvidia.py

Best weights are saved to:
    runs/gender_yolo11_nvidia/weights/best.pt

To resume an interrupted run, set RESUME = True below.
"""

import torch
from pathlib import Path
from ultralytics import YOLO

# ═══════════════════════════════════ CONFIG ══════════════════════════════════

DATA_YAML = Path("C:/Users/gtx1070/Desktop/gender_data/combined_gender_dataset/data.yaml")

# Model size: n (nano) | s (small) | m (medium) | l (large) | x (xlarge)
# Recommendation by VRAM:
#   4–6 GB  → yolo11n or yolo11s
#   8–12 GB → yolo11m
#   16+ GB  → yolo11l or yolo11x
BASE_MODEL = "yolo26s.pt"

PROJECT  = Path("C:/Users/gtx1070//Desktop/gender_data/runs")
RUN_NAME = "gender_yolo26_nvidia"

# ── Training ─────────────────────────────────────────────────────────────────
EPOCHS       = 50
IMG_SIZE     = 640
BATCH        = 20     # increase to 64 on GPUs with 16+ GB VRAM; lower to 16 if OOM
WORKERS      = 4      # NVIDIA GPUs benefit from more dataloader workers than MPS
DEVICE       = "0"    # CUDA device index — "0" for first GPU, "0,1" for multi-GPU
AMP          = True   # Mixed precision — stable and recommended on NVIDIA CUDA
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
    print(f"CUDA available   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU              : {torch.cuda.get_device_name(0)}")
        print(f"VRAM             : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        raise RuntimeError(
            "CUDA is not available. "
            "Ensure you have an NVIDIA GPU with the correct CUDA-enabled PyTorch installed.\n"
            "Install: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
        )
    print(f"Training device  : cuda:{DEVICE}")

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
        if BASE_MODEL != "yolo26s.pt":
            raise ValueError(f"BASE_MODEL must be 'yolo26s.pt', got: {BASE_MODEL}")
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
