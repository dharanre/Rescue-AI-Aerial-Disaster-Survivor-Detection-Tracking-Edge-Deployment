"""Comprehensive evaluation of the aerial survivor detector on unseen test footage.

Reports:
- Overall Precision, Recall, F1, mAP@50, mAP@50-95, Confusion Matrix (TP/FP/FN)
- Small-person detection recall across pixel area buckets (tiny <16x16, small <32x32, medium, large)
- Performance sliced by ground-truth occlusion level (none, partial, heavy)
- Performance sliced by image lighting condition (low_light, normal, bright)
- Sample annotated prediction images (including failure/FP/FN visualizations)
- Optional parity comparison against an exported NCNN model
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".ultralytics"))

import cv2
import numpy as np
import yaml

CONFIGS_DIR = ROOT_DIR / "configs"
WEIGHTS_DIR = ROOT_DIR / "weights"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORTS_DIR = ROOT_DIR / "reports"


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def draw_eval_overlay(
    image_bgr: np.ndarray,
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_confs: np.ndarray,
    matched_gt: set[int],
    matched_pred: set[int],
) -> np.ndarray:
    """Draw GT (green=matched, red=FN) and Predictions (cyan=TP, orange=FP)."""
    vis = image_bgr.copy()
    for gi, box in enumerate(gt_boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = (0, 200, 0) if gi in matched_gt else (0, 0, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if gi not in matched_gt:
            cv2.putText(vis, "FN", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    for pi, box in enumerate(pred_boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = (255, 220, 0) if pi in matched_pred else (0, 140, 255)
        tag = f"TP {pred_confs[pi]:.2f}" if pi in matched_pred else f"FP {pred_confs[pi]:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
        cv2.putText(vis, tag, (x1, min(vis.shape[0] - 4, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    return vis


def evaluate_model(
    model_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    conf: float = 0.25,
    iou_nms: float = 0.45,
    iou_match: float = 0.50,
    device: str = "auto",
    max_images: int = 0,
    save_samples: int = 16,
    out_prefix: str = "eval",
) -> dict[str, Any]:
    """Run Ultralytics mAP validation plus fine-grained scale/occlusion/lighting evaluation."""
    from ultralytics import YOLO

    if device == "auto":
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"

    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_root = Path(data_cfg["path"])
    split_rel = data_cfg.get(split, f"images/{split}")
    images_dir = dataset_root / split_rel
    if not images_dir.exists():
        raise FileNotFoundError(f"Split images dir not found: {images_dir}")

    labels_dir = dataset_root / "labels" / split
    metadata_path = REPORTS_DIR / "visdrone_metadata.json"
    metadata_map: dict[str, Any] = {}
    if metadata_path.exists():
        metadata_map = json.loads(metadata_path.read_text(encoding="utf-8"))

    model = YOLO(str(model_path), task="detect")

    # 1. Official Ultralytics mAP / confusion matrix evaluation
    val_project = OUTPUTS_DIR / f"{out_prefix}_ultralytics"
    val_metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        conf=0.001,
        iou=0.60,
        device=device if model_path.suffix == ".pt" else "cpu",
        batch=4 if model_path.suffix == ".pt" else 1,
        workers=0 if model_path.suffix != ".pt" else 2,
        project=str(val_project),
        name=model_path.stem,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    box_metrics = val_metrics.box

    # 2. Operating-point evaluation across scale, occlusion, and lighting slices
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if max_images > 0:
        image_paths = image_paths[:max_images]

    total_tp = 0
    total_fp = 0
    total_fn = 0
    scale_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"matched": 0, "total": 0})
    occ_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"matched": 0, "total": 0})
    light_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    samples_dir = OUTPUTS_DIR / f"{out_prefix}_samples" / model_path.stem
    samples_dir.mkdir(parents=True, exist_ok=True)
    saved_sample_count = 0

    infer_device = device if model_path.suffix == ".pt" else "cpu"

    for idx, img_path in enumerate(image_paths):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_h, img_w = img_bgr.shape[:2]

        meta_key = f"{split}/{img_path.name}"
        meta = metadata_map.get(meta_key)

        gt_boxes_list: list[list[float]] = []
        gt_scales: list[str] = []
        gt_occs: list[str] = []
        lighting = "unknown"

        if meta is not None:
            lighting = meta.get("lighting", "unknown")
            for b in meta.get("boxes", []):
                gt_boxes_list.append(b["xyxy"])
                gt_scales.append(b["scale_bucket"])
                occ_lbl = {0: "none", 1: "partial", 2: "heavy"}.get(
                    int(b.get("occlusion", 0)), "unknown"
                )
                gt_occs.append(occ_lbl)
        else:
            # Fallback to YOLO label txt if metadata absent
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            luma = float(np.mean(gray))
            lighting = "low_light" if luma < 75 else ("bright" if luma > 180 else "normal")
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        _, xc, yc, nw, nh = map(float, parts)
                        bw = nw * img_w
                        bh = nh * img_h
                        x1 = (xc - nw / 2.0) * img_w
                        y1 = (yc - nh / 2.0) * img_h
                        x2 = (xc + nw / 2.0) * img_w
                        y2 = (yc + nh / 2.0) * img_h
                        gt_boxes_list.append([x1, y1, x2, y2])
                        area = bw * bh
                        gt_scales.append(
                            "tiny"
                            if area < 256
                            else ("small" if area < 1024 else ("medium" if area < 9216 else "large"))
                        )
                        gt_occs.append("unknown")

        gt_boxes = np.asarray(gt_boxes_list, dtype=np.float32).reshape(-1, 4)

        preds = model.predict(
            source=img_bgr,
            imgsz=imgsz,
            conf=conf,
            iou=iou_nms,
            device=infer_device,
            verbose=False,
        )
        res = preds[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pred_confs = res.boxes.conf.cpu().numpy().astype(np.float32)
            order = np.argsort(-pred_confs)
            pred_boxes = pred_boxes[order]
            pred_confs = pred_confs[order]
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_confs = np.zeros((0,), dtype=np.float32)

        iou_mat = box_iou_matrix(pred_boxes, gt_boxes)
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()

        for pi in range(len(pred_boxes)):
            if len(gt_boxes) == 0:
                break
            best_gi = int(np.argmax(iou_mat[pi]))
            if iou_mat[pi, best_gi] >= iou_match and best_gi not in matched_gt:
                matched_gt.add(best_gi)
                matched_pred.add(pi)

        tp = len(matched_pred)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - len(matched_gt)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        light_stats[lighting]["tp"] += tp
        light_stats[lighting]["fp"] += fp
        light_stats[lighting]["fn"] += fn

        for gi in range(len(gt_boxes)):
            sc = gt_scales[gi]
            oc = gt_occs[gi]
            scale_stats[sc]["total"] += 1
            occ_stats[oc]["total"] += 1
            if gi in matched_gt:
                scale_stats[sc]["matched"] += 1
                occ_stats[oc]["matched"] += 1

        if saved_sample_count < save_samples and (idx % max(1, len(image_paths) // save_samples) == 0 or fn > 2):
            vis = draw_eval_overlay(img_bgr, gt_boxes, pred_boxes, pred_confs, matched_gt, matched_pred)
            cv2.imwrite(str(samples_dir / f"{img_path.stem}_eval.jpg"), vis)
            saved_sample_count += 1

    # Aggregate small-person combined bucket (<32x32 px = tiny + small)
    small_combined_matched = scale_stats["tiny"]["matched"] + scale_stats["small"]["matched"]
    small_combined_total = scale_stats["tiny"]["total"] + scale_stats["small"]["total"]

    operating = compute_prf(total_tp, total_fp, total_fn)
    report: dict[str, Any] = {
        "model": str(model_path),
        "split": split,
        "images_evaluated": len(image_paths),
        "imgsz": imgsz,
        "conf_threshold": conf,
        "iou_nms": iou_nms,
        "iou_match": iou_match,
        "ultralytics_metrics": {
            "mAP50": round(float(box_metrics.map50), 4),
            "mAP50_95": round(float(box_metrics.map), 4),
            "mean_precision": round(float(box_metrics.mp), 4),
            "mean_recall": round(float(box_metrics.mr), 4),
        },
        "operating_point_metrics": operating,
        "confusion_counts": {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "TN_note": "Object detection has unbounded background; TN is not defined per-box.",
        },
        "scale_recall": {
            bucket: {
                "matched": vals["matched"],
                "total": vals["total"],
                "recall": round(vals["matched"] / vals["total"], 4) if vals["total"] > 0 else None,
            }
            for bucket, vals in sorted(scale_stats.items())
        },
        "small_person_lt32px_recall": {
            "matched": small_combined_matched,
            "total": small_combined_total,
            "recall": round(small_combined_matched / small_combined_total, 4)
            if small_combined_total > 0
            else None,
        },
        "occlusion_recall": {
            occ: {
                "matched": vals["matched"],
                "total": vals["total"],
                "recall": round(vals["matched"] / vals["total"], 4) if vals["total"] > 0 else None,
            }
            for occ, vals in sorted(occ_stats.items())
        },
        "lighting_metrics": {
            cond: compute_prf(vals["tp"], vals["fp"], vals["fn"])
            for cond, vals in sorted(light_stats.items())
        },
        "sample_visualizations_dir": str(samples_dir),
        "ultralytics_plots_dir": str(val_project / model_path.stem),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_json = REPORTS_DIR / f"{out_prefix}_report.json"
    report_md = REPORTS_DIR / f"{out_prefix}_report.md"
    chart_png = REPORTS_DIR / f"{out_prefix}_breakdown.png"
    save_eval_charts(report, chart_png)
    report["breakdown_chart"] = str(chart_png)
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_eval_markdown(report, report_md)
    return report


def save_eval_charts(report: dict[str, Any], out_png: Path) -> None:
    """Plot scale recall, occlusion recall, and lighting F1/precision/recall breakdown."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # 1. Scale recall
    scale_order = [k for k in ("tiny", "small", "medium", "large") if k in report["scale_recall"]]
    scale_vals = [report["scale_recall"][k]["recall"] or 0.0 for k in scale_order]
    axes[0].bar(scale_order, scale_vals, color="#2a7de1")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Recall by Person Scale")
    axes[0].set_ylabel("Recall (IoU >= 0.5)")

    # 2. Occlusion recall
    occ_order = [k for k in ("none", "partial", "heavy") if k in report["occlusion_recall"]]
    occ_vals = [report["occlusion_recall"][k]["recall"] or 0.0 for k in occ_order]
    axes[1].bar(occ_order, occ_vals, color="#e07a2b")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Recall by Occlusion Level")

    # 3. Lighting F1 / Precision / Recall
    light_keys = sorted(report["lighting_metrics"].keys())
    x = np.arange(len(light_keys))
    w = 0.25
    p_vals = [report["lighting_metrics"][k]["precision"] for k in light_keys]
    r_vals = [report["lighting_metrics"][k]["recall"] for k in light_keys]
    f1_vals = [report["lighting_metrics"][k]["f1"] for k in light_keys]
    axes[2].bar(x - w, p_vals, width=w, label="Precision")
    axes[2].bar(x, r_vals, width=w, label="Recall")
    axes[2].bar(x + w, f1_vals, width=w, label="F1")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(light_keys)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_title("Performance by Lighting")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def write_eval_markdown(report: dict[str, Any], out_md: Path) -> None:
    um = report["ultralytics_metrics"]
    op = report["operating_point_metrics"]
    lines = [
        "# Survivor Detection Evaluation Report",
        "",
        f"- **Model**: `{report['model']}`",
        f"- **Split (Unseen)**: `{report['split']}` ({report['images_evaluated']} images)",
        f"- **Image Size**: `{report['imgsz']}` | **Conf**: `{report['conf_threshold']}` | **NMS IoU**: `{report['iou_nms']}`",
        "",
        "## Aggregate Metrics",
        "",
        f"- **mAP@50**: `{um['mAP50']}`",
        f"- **mAP@50-95**: `{um['mAP50_95']}`",
        f"- **Precision (operating point)**: `{op['precision']}`",
        f"- **Recall (operating point)**: `{op['recall']}`",
        f"- **F1 Score (operating point)**: `{op['f1']}`",
        f"- **Confusion Counts**: TP=`{op['tp']}`, FP=`{op['fp']}`, FN=`{op['fn']}`",
        "",
        "## Small-Person Detection Performance",
        "",
        f"- **Combined Small (<32x32 px) Recall**: `{report['small_person_lt32px_recall']}`",
        "| Scale Bucket | Matched | Total GT | Recall |",
        "|---|---:|---:|---:|",
    ]
    for bucket, vals in report["scale_recall"].items():
        lines.append(f"| {bucket} | {vals['matched']} | {vals['total']} | {vals['recall']} |")

    lines.extend(["", "## Occlusion Performance", "", "| Occlusion | Matched | Total GT | Recall |", "|---|---:|---:|---:|"])
    for occ, vals in report["occlusion_recall"].items():
        lines.append(f"| {occ} | {vals['matched']} | {vals['total']} | {vals['recall']} |")

    lines.extend(["", "## Lighting Performance", "", "| Lighting | TP | FP | FN | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for cond, vals in report["lighting_metrics"].items():
        lines.append(
            f"| {cond} | {vals['tp']} | {vals['fp']} | {vals['fn']} | "
            f"{vals['precision']} | {vals['recall']} | {vals['f1']} |"
        )

    lines.extend(
        [
            "",
            f"- **Sample Annotated Images**: `{report['sample_visualizations_dir']}`",
            f"- **Ultralytics Confusion Matrix & PR Curves**: `{report['ultralytics_plots_dir']}`",
        ]
    )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate aerial survivor detection model.")
    parser.add_argument("--model", type=Path, default=WEIGHTS_DIR / "best.pt")
    parser.add_argument("--data", type=Path, default=CONFIGS_DIR / "visdrone_person.yaml")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=None, help="Defaults to tuned conf from inference_config.yaml if present.")
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-images", type=int, default=0, help="0 evaluates all images in split.")
    parser.add_argument("--out-prefix", type=str, default="eval")
    args = parser.parse_args()

    conf = args.conf
    if conf is None:
        inf_cfg = CONFIGS_DIR / "inference_config.yaml"
        if inf_cfg.exists():
            conf = float(yaml.safe_load(inf_cfg.read_text(encoding="utf-8")).get("conf_threshold", 0.25))
        else:
            conf = 0.25

    report = evaluate_model(
        model_path=args.model,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=conf,
        iou_nms=args.iou,
        device=args.device,
        max_images=args.max_images,
        out_prefix=args.out_prefix,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
