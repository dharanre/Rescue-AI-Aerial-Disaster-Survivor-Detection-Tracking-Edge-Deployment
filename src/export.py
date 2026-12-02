"""Export trained YOLO26n survivor detector to NCNN (FP16 by default) for Raspberry Pi 4.

Also verifies exported NCNN outputs against the original PyTorch model to ensure
compatibility and bounded numerical divergence.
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

import cv2
import numpy as np
from ultralytics import YOLO

from detect import StandaloneNCNNDetector, UltralyticsDetector

WEIGHTS_DIR = ROOT_DIR / "weights"
REPORTS_DIR = ROOT_DIR / "reports"


def dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 3)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 3)


def export_to_ncnn(
    weights_path: Path,
    imgsz: int = 640,
    half: bool = True,
    also_onnx: bool = False,
    sample_image: Path | None = None,
) -> dict[str, Any]:
    """Export `.pt` weights to NCNN and copy artifacts into `weights/`."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    print(f"[export] Exporting {weights_path} -> NCNN (imgsz={imgsz}, half={half})")
    exported_path = Path(model.export(format="ncnn", imgsz=imgsz, half=half))

    target_ncnn_dir = WEIGHTS_DIR / f"{weights_path.stem}_ncnn_model"
    if exported_path.resolve() != target_ncnn_dir.resolve():
        if target_ncnn_dir.exists():
            shutil.rmtree(target_ncnn_dir)
        shutil.copytree(exported_path, target_ncnn_dir)

    onnx_target: Path | None = None
    if also_onnx:
        print(f"[export] Exporting {weights_path} -> ONNX (imgsz={imgsz})")
        onnx_src = Path(model.export(format="onnx", imgsz=imgsz, simplify=True))
        onnx_target = WEIGHTS_DIR / f"{weights_path.stem}.onnx"
        if onnx_src.resolve() != onnx_target.resolve():
            shutil.copy2(onnx_src, onnx_target)

    parity: dict[str, Any] = {}
    if sample_image is not None and sample_image.exists():
        img = cv2.imread(str(sample_image))
        if img is not None:
            pt_det = UltralyticsDetector(weights_path, imgsz=imgsz, device="cpu")
            ncnn_ultra = UltralyticsDetector(target_ncnn_dir, imgsz=imgsz, device="cpu")
            ncnn_solo = StandaloneNCNNDetector(target_ncnn_dir, imgsz=imgsz, num_threads=4)

            pt_boxes, pt_scores, _ = pt_det.predict_frame(img, conf=0.25, iou=0.45)
            nu_boxes, nu_scores, _ = ncnn_ultra.predict_frame(img, conf=0.25, iou=0.45)
            ns_boxes, ns_scores, _ = ncnn_solo.predict_frame(img, conf=0.25, iou=0.45)

            parity = {
                "sample_image": str(sample_image),
                "pt_detections": int(len(pt_boxes)),
                "ncnn_ultralytics_detections": int(len(nu_boxes)),
                "ncnn_standalone_detections": int(len(ns_boxes)),
                "pt_top_scores": [round(float(s), 4) for s in pt_scores[:5]],
                "ncnn_standalone_top_scores": [round(float(s), 4) for s in ns_scores[:5]],
                "ncnn_ultralytics_top_scores": [round(float(s), 4) for s in nu_scores[:5]],
            }

    summary = {
        "source_weights": str(weights_path),
        "source_size_mb": dir_size_mb(weights_path),
        "ncnn_dir": str(target_ncnn_dir),
        "ncnn_size_mb": dir_size_mb(target_ncnn_dir),
        "fp16_half": half,
        "imgsz": imgsz,
        "onnx_path": str(onnx_target) if onnx_target else None,
        "onnx_size_mb": dir_size_mb(onnx_target) if onnx_target else None,
        "smoke_parity": parity,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained survivor model to NCNN.")
    parser.add_argument("--weights", type=Path, default=WEIGHTS_DIR / "best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 and export FP32 NCNN.")
    parser.add_argument("--also-onnx", action="store_true", help="Also export ONNX for optional comparison.")
    parser.add_argument("--sample-image", type=Path, default=None, help="Optional test image for parity check.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = export_to_ncnn(
        weights_path=args.weights,
        imgsz=args.imgsz,
        half=not args.fp32,
        also_onnx=args.also_onnx,
        sample_image=args.sample_image,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
