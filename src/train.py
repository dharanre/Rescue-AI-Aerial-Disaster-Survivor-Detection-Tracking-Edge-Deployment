"""Train YOLO26n (or fallback YOLO11n) aerial survivor detector on Windows CUDA.

Optimized for RTX 3050 Laptop (4 GB VRAM) and 16 GB system RAM:
- Mixed precision (AMP) enabled
- Conservative batch size (default 4, auto-fallback to 2 on CUDA OOM)
- Disk-backed data loading (`cache=False`, `workers=2`) to avoid RAM exhaustion
- Aerial + occlusion augmentations (scaling, brightness/contrast, blur, noise, erasing)
- Smoke-test mode (`--smoke-test`) before full training
- Validation confidence-threshold sweep to calibrate operating threshold
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".ultralytics"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import psutil
import torch
from ultralytics import YOLO
import yaml

CONFIGS_DIR = ROOT_DIR / "configs"
WEIGHTS_DIR = ROOT_DIR / "weights"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORTS_DIR = ROOT_DIR / "reports"


def check_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[cuda] Using GPU 0: {name} ({vram_gb:.2f} GB VRAM)")
        return "0"
    print("[warn] CUDA not available; falling back to CPU.")
    return "cpu"


def build_albumentations_transforms() -> list[Any] | None:
    """Build aerial-specific Albumentations transforms (blur, noise, contrast, partial occlusion)."""
    try:
        import albumentations as A
    except ImportError:
        return None

    return [
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.4),
        A.OneOf(
            [
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MotionBlur(blur_limit=(3, 5), p=1.0),
            ],
            p=0.25,
        ),
        A.GaussNoise(p=0.2),
        A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(8, 28),
            hole_width_range=(8, 28),
            p=0.25,
        ),
    ]


def tune_confidence_threshold(
    model_path: Path, data_yaml: Path, imgsz: int, device: str
) -> dict[str, Any]:
    """Sweep confidence thresholds on validation split using Ultralytics validator curves."""
    model = YOLO(str(model_path))
    val_workers = 1 if (psutil.virtual_memory().available / 1e9) < 4.0 else 2
    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        device=device,
        batch=4,
        workers=val_workers,
        project=str(OUTPUTS_DIR / "val"),
        name="threshold_sweep",
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    # Ultralytics exposes precision/recall/f1 curves across 1000 confidence bins [0..1]
    box = metrics.box
    best_conf = 0.25
    best_f1 = 0.0
    sweep_rows: list[dict[str, float]] = []

    if hasattr(box, "curves_results") and box.curves_results:
        # F1 curve is typically index 1 in curves_results: (x_conf, y_f1)
        # Also box.f1_curve has shape (nc, 1000) and box.px has shape (1000,)
        pass

    px = getattr(box, "px", None)
    f1_curve = getattr(box, "f1_curve", None)
    p_curve = getattr(box, "p_curve", None)
    r_curve = getattr(box, "r_curve", None)

    if px is not None and f1_curve is not None and len(f1_curve) > 0:
        f1_vals = np.asarray(f1_curve[0], dtype=float)
        p_vals = np.asarray(p_curve[0], dtype=float) if p_curve is not None else np.zeros_like(f1_vals)
        r_vals = np.asarray(r_curve[0], dtype=float) if r_curve is not None else np.zeros_like(f1_vals)
        confs = np.asarray(px, dtype=float)
        best_idx = int(np.argmax(f1_vals))
        best_conf = float(confs[best_idx])
        best_f1 = float(f1_vals[best_idx])

        for target_c in np.arange(0.10, 0.85, 0.05):
            idx = int(np.argmin(np.abs(confs - target_c)))
            sweep_rows.append(
                {
                    "conf": round(float(confs[idx]), 3),
                    "precision": round(float(p_vals[idx]), 4),
                    "recall": round(float(r_vals[idx]), 4),
                    "f1": round(float(f1_vals[idx]), 4),
                }
            )

    summary = {
        "model": str(model_path),
        "split": "val",
        "imgsz": imgsz,
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "mean_precision": round(float(box.mp), 4),
        "mean_recall": round(float(box.mr), 4),
        "recommended_conf_max_f1": round(best_conf, 3),
        "max_f1_on_val": round(best_f1, 4),
        "threshold_sweep": sweep_rows,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "threshold_tuning.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def train_model(args: argparse.Namespace) -> int:
    device = check_device(args.device)
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Run src/data_prepare.py first.")

    if args.tune_only:
        best_weights = WEIGHTS_DIR / "best.pt"
        if not best_weights.exists():
            raise FileNotFoundError(f"Trained weights not found: {best_weights}")
        print(f"[tune] Sweeping validation confidence thresholds for {best_weights}...")
        tuning = tune_confidence_threshold(best_weights, data_yaml, args.imgsz, device)
        inf_cfg = {
            "model_weights": str(best_weights.resolve()),
            "imgsz": args.imgsz,
            "conf_threshold": tuning["recommended_conf_max_f1"],
            "iou_threshold": 0.45,
            "class_names": {0: "person"},
        }
        (CONFIGS_DIR / "inference_config.yaml").write_text(
            yaml.safe_dump(inf_cfg, sort_keys=False), encoding="utf-8"
        )
        print(f"[tune] Recommended confidence={tuning['recommended_conf_max_f1']} (val F1={tuning['max_f1_on_val']})")
        return 0

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    run_name = args.name or ("smoke_yolo26n" if args.smoke_test else "yolo26n_visdrone_person")
    epochs = 2 if args.smoke_test else args.epochs
    fraction = 0.08 if args.smoke_test else args.fraction

    avail_ram_gb = psutil.virtual_memory().available / 1e9
    effective_workers = args.workers
    if avail_ram_gb < 4.0 and effective_workers > 1:
        print(f"[ram-guard] Available RAM is {avail_ram_gb:.2f} GB; clamping workers {effective_workers} -> 1")
        effective_workers = 1

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "workers": effective_workers,
        "amp": True,
        "cache": False,
        "patience": args.patience,
        "save": True,
        "save_period": 1 if args.smoke_test else 5,
        "project": str(OUTPUTS_DIR / "train"),
        "name": run_name,
        "exist_ok": True,
        "pretrained": True,
        "fraction": fraction,
        "optimizer": "auto",
        "cos_lr": True,
        "close_mosaic": 10,
        # Aerial / survivor-relevant augmentations
        "scale": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.6,
        "hsv_v": 0.45,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,
        "erasing": 0.3,
        "plots": True,
        "val": True,
    }

    albu = build_albumentations_transforms()
    if albu is not None:
        train_kwargs["augmentations"] = albu

    # Persist exact training configuration before launch
    cfg_save_path = CONFIGS_DIR / f"{run_name}_train_config.yaml"
    serializable_kwargs = {
        k: ([str(t) for t in v] if k == "augmentations" else v) for k, v in train_kwargs.items()
    }
    serializable_kwargs["base_model"] = args.model
    cfg_save_path.write_text(yaml.safe_dump(serializable_kwargs, sort_keys=False), encoding="utf-8")

    print(f"[train] Starting {args.model} | run={run_name} | epochs={epochs} | imgsz={args.imgsz} | batch={args.batch}")
    model = YOLO(args.model)

    try:
        results = model.train(**train_kwargs)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and args.batch > 2:
            print("[warn] CUDA OOM with batch={}; retrying with batch=2".format(args.batch))
            torch.cuda.empty_cache()
            train_kwargs["batch"] = 2
            model = YOLO(args.model)
            results = model.train(**train_kwargs)
        else:
            raise

    save_dir = Path(results.save_dir)
    best_src = save_dir / "weights" / "best.pt"
    last_src = save_dir / "weights" / "last.pt"

    if best_src.exists():
        dst_best = WEIGHTS_DIR / (f"{run_name}_best.pt" if args.smoke_test else "best.pt")
        shutil.copy2(best_src, dst_best)
        print(f"[saved] Best weights -> {dst_best}")
    if last_src.exists():
        dst_last = WEIGHTS_DIR / (f"{run_name}_last.pt" if args.smoke_test else "last.pt")
        shutil.copy2(last_src, dst_last)
        print(f"[saved] Last checkpoint -> {dst_last}")

    if not args.smoke_test and best_src.exists():
        print("[tune] Sweeping validation confidence thresholds...")
        tuning = tune_confidence_threshold(best_src, data_yaml, args.imgsz, device)
        inf_cfg = {
            "model_weights": str((WEIGHTS_DIR / "best.pt").resolve()),
            "imgsz": args.imgsz,
            "conf_threshold": tuning["recommended_conf_max_f1"],
            "iou_threshold": 0.45,
            "class_names": {0: "person"},
        }
        (CONFIGS_DIR / "inference_config.yaml").write_text(
            yaml.safe_dump(inf_cfg, sort_keys=False), encoding="utf-8"
        )
        print(f"[tune] Recommended confidence={tuning['recommended_conf_max_f1']} (val F1={tuning['max_f1_on_val']})")

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO26n aerial survivor detector.")
    parser.add_argument("--model", type=str, default=str(WEIGHTS_DIR / "yolo26n.pt"), help="Pretrained YOLO model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=CONFIGS_DIR / "visdrone_person.yaml",
        help="Path to YOLO dataset YAML.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (2-4 recommended for 4GB VRAM).")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers (safe for Windows 16GB RAM).")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction to use (0-1].")
    parser.add_argument("--device", type=str, default="auto", help="'auto', '0', or 'cpu'.")
    parser.add_argument("--name", type=str, default=None, help="Run name under outputs/train.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a short 2-epoch 8% smoke test.")
    parser.add_argument("--tune-only", action="store_true", help="Only run validation threshold tuning on weights/best.pt.")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(train_model(parse_args()))
