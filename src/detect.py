"""Survivor detection runner supporting PyTorch (.pt), ONNX, and NCNN models.

Works on both Windows GPU/CPU and Raspberry Pi 4 CPU (supports pure-NCNN
inference without requiring PyTorch when running on edge devices).
Emits structured FrameInferencePacket records via integration.py and optional
annotated video/image outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import cv2
import numpy as np
import yaml

from integration import (
    DetectionRecord,
    FrameInferencePacket,
    JsonlDetectionSink,
    ShrikeFiSensorPacket,
    new_flight_id,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT_DIR / "configs"
WEIGHTS_DIR = ROOT_DIR / "weights"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def letterbox(
    img: np.ndarray, new_shape: int | tuple[int, int] = 640, color: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while preserving aspect ratio (standard YOLO preprocessing)."""
    shape = img.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Pure NumPy Greedy Non-Maximum Suppression on (N, 4) xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class StandaloneNCNNDetector:
    """Lightweight NCNN-only detector (no PyTorch/Ultralytics required at runtime)."""

    def __init__(
        self,
        model_dir: Path,
        imgsz: int = 640,
        num_threads: int = 4,
        class_names: dict[int, str] | None = None,
    ) -> None:
        import ncnn

        self.model_dir = Path(model_dir)
        self.imgsz = imgsz
        self.class_names = class_names or {0: "person"}

        param_candidates = list(self.model_dir.glob("*.param"))
        bin_candidates = list(self.model_dir.glob("*.bin"))
        if not param_candidates or not bin_candidates:
            raise FileNotFoundError(f"NCNN .param/.bin not found in {self.model_dir}")

        meta_file = self.model_dir / "metadata.yaml"
        if meta_file.exists():
            meta = yaml.safe_load(meta_file.read_text(encoding="utf-8")) or {}
            if isinstance(meta.get("names"), dict):
                self.class_names = {int(k): str(v) for k, v in meta["names"].items()}
            if isinstance(meta.get("imgsz"), (list, tuple)) and len(meta["imgsz"]) >= 2:
                self.imgsz = int(meta["imgsz"][0])

        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = num_threads
        self.net.load_param(str(param_candidates[0]))
        self.net.load_model(str(bin_candidates[0]))
        self.input_names = self.net.input_names()
        self.output_names = self.net.output_names()
        self._ncnn = ncnn

    def predict_frame(
        self, frame_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (boxes_xyxy, scores, class_ids) in original image pixel coordinates."""
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, ratio, (dw, dh) = letterbox(frame_bgr, new_shape=self.imgsz)

        mat_in = self._ncnn.Mat.from_pixels(
            padded, self._ncnn.Mat.PixelType.PIXEL_BGR2RGB, padded.shape[1], padded.shape[0]
        )
        mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1 / 255.0, 1 / 255.0, 1 / 255.0])

        ex = self.net.create_extractor()
        ex.input(self.input_names[0], mat_in)
        ret, mat_out = ex.extract(self.output_names[-1])
        if ret != 0:
            raise RuntimeError(f"NCNN extract failed with code {ret}")

        out = np.array(mat_out, copy=True)
        boxes_xyxy, scores, cls_ids = self._decode_output(out, conf=conf, iou=iou)
        if len(boxes_xyxy) > 0:
            boxes_xyxy[:, [0, 2]] = np.clip((boxes_xyxy[:, [0, 2]] - dw) / ratio, 0.0, orig_w)
            boxes_xyxy[:, [1, 3]] = np.clip((boxes_xyxy[:, [1, 3]] - dh) / ratio, 0.0, orig_h)
        return boxes_xyxy, scores, cls_ids

    def _decode_output(
        self, out: np.ndarray, conf: float, iou: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode either Ultralytics end2end (N, 6) [x1,y1,x2,y2,conf,cls] or dense (4+nc, M) head."""
        if out.ndim == 3:
            out = out[0]

        # Case 1: End-to-end head (e.g., YOLO26n NMS-free output shape (300, 6) or (6, 300))
        if out.ndim == 2 and (out.shape[1] == 6 or out.shape[0] == 6):
            preds = out if out.shape[1] == 6 else out.T
            mask = preds[:, 4] >= conf
            preds = preds[mask]
            if len(preds) == 0:
                return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
            boxes = preds[:, :4].astype(np.float32)
            scores = preds[:, 4].astype(np.float32)
            cls_ids = preds[:, 5].astype(np.int32)
            return boxes, scores, cls_ids

        # Case 2: Standard dense YOLO output (4+nc, num_anchors) or (num_anchors, 4+nc)
        if out.ndim == 2:
            nc = len(getattr(self, "class_names", {0: "person"}))
            expected_dim = 4 + nc
            if out.shape[0] == expected_dim and out.shape[1] != expected_dim:
                preds = out.T
            elif out.shape[1] == expected_dim:
                preds = out
            elif out.shape[0] < out.shape[1] and out.shape[0] <= 128:
                preds = out.T
            else:
                preds = out
            if preds.shape[1] <= 4:
                return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
            cls_scores = preds[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
            scores = cls_scores[np.arange(len(preds)), cls_ids].astype(np.float32)
            mask = scores >= conf
            if not np.any(mask):
                return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
            preds = preds[mask]
            scores = scores[mask]
            cls_ids = cls_ids[mask]
            cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
            boxes = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1).astype(
                np.float32
            )
            keep = nms_xyxy(boxes, scores, iou_thresh=iou)
            return boxes[keep], scores[keep], cls_ids[keep]

        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)


class UltralyticsDetector:
    """Wrapper around ultralytics.YOLO for .pt, .onnx, or _ncnn_model inference."""

    def __init__(self, model_path: Path, imgsz: int = 640, device: str = "cpu") -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="detect")
        self.imgsz = imgsz
        self.device = device
        names = getattr(self.model, "names", {0: "person"})
        self.class_names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {0: "person"}

    def predict_frame(
        self, frame_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
        boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = res.boxes.conf.cpu().numpy().astype(np.float32)
        cls_ids = res.boxes.cls.cpu().numpy().astype(np.int32)
        return boxes, scores, cls_ids


def load_detector(
    model_path: Path, imgsz: int = 640, device: str = "cpu", backend: str = "auto", num_threads: int = 4
) -> tuple[Any, str]:
    """Load either StandaloneNCNNDetector or UltralyticsDetector."""
    model_path = Path(model_path)
    is_ncnn = model_path.is_dir() and any(model_path.glob("*.param"))
    if backend == "ncnn_standalone" or (backend == "auto" and is_ncnn):
        return StandaloneNCNNDetector(model_path, imgsz=imgsz, num_threads=num_threads), "ncnn_standalone"
    return UltralyticsDetector(model_path, imgsz=imgsz, device=device), f"ultralytics_{model_path.suffix.lstrip('.') or 'ncnn'}"


def iter_source_frames(source: str | Path) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_number, timestamp_sec, frame_bgr) from camera, video, or image folder."""
    src_str = str(source)
    if src_str.isdigit():
        cap = cv2.VideoCapture(int(src_str))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {src_str}")
        t0 = time.monotonic()
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, time.monotonic() - t0, frame
                idx += 1
        finally:
            cap.release()
        return

    src_path = Path(source)
    if src_path.is_dir():
        imgs = sorted(
            p for p in src_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        for idx, img_p in enumerate(imgs):
            frame = cv2.imread(str(img_p))
            if frame is not None:
                yield idx, idx / 30.0, frame
        return

    if src_path.is_file() and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise RuntimeError(f"Failed to read image: {src_path}")
        yield 0, 0.0, frame
        return

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {src_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, idx / fps, frame
            idx += 1
    finally:
        cap.release()


def draw_detections(frame: np.ndarray, detections: list[DetectionRecord]) -> np.ndarray:
    vis = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        color = (0, 220, 0) if det.confirmed or det.track_id is None else (0, 200, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        id_part = f" ID:{det.track_id}" if det.track_id is not None else ""
        label = f"{det.class_label}{id_part} {det.confidence:.2f}"
        cv2.putText(vis, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return vis


def run_detection(args: argparse.Namespace) -> int:
    detector, backend_name = load_detector(
        args.model, imgsz=args.imgsz, device=args.device, backend=args.backend, num_threads=args.threads
    )
    flight_id = args.flight_id or new_flight_id("detect")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{flight_id}_detections.jsonl"

    writer: cv2.VideoWriter | None = None
    frame_count = 0
    total_ms = 0.0

    with JsonlDetectionSink(jsonl_path) as sink:
        for frame_idx, ts_sec, frame in iter_source_frames(args.source):
            t0 = time.perf_counter()
            boxes, scores, cls_ids = detector.predict_frame(frame, conf=args.conf, iou=args.iou)
            inf_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += inf_ms

            dets = [
                DetectionRecord(
                    bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    class_id=int(cid),
                    class_label=detector.class_names.get(int(cid), "person"),
                    confidence=float(sc),
                    track_id=None,
                    frame_number=frame_idx,
                    timestamp_sec=ts_sec,
                    confirmed=False,
                )
                for b, sc, cid in zip(boxes, scores, cls_ids)
            ]

            packet = FrameInferencePacket(
                flight_id=flight_id,
                frame_number=frame_idx,
                timestamp_sec=ts_sec,
                image_width=frame.shape[1],
                image_height=frame.shape[0],
                inference_ms=inf_ms,
                detections=dets,
                confirmed_person_count=0,
                active_track_count=len(dets),
                model_name=str(args.model.name),
                backend=backend_name,
                sensor_context=ShrikeFiSensorPacket(flight_id=flight_id, timestamp_sec=ts_sec),
            )
            sink.on_frame(packet)

            if args.save_video:
                if writer is None:
                    out_vid = out_dir / f"{flight_id}_annotated.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_vid), fourcc, args.fps, (frame.shape[1], frame.shape[0]))
                writer.write(draw_detections(frame, dets))
            elif args.save_frames and frame_idx < 20:
                cv2.imwrite(str(out_dir / f"{flight_id}_frame_{frame_idx:05d}.jpg"), draw_detections(frame, dets))

            frame_count += 1
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

    if writer is not None:
        writer.release()

    avg_ms = total_ms / max(1, frame_count)
    print(
        json.dumps(
            {
                "flight_id": flight_id,
                "frames": frame_count,
                "avg_inference_ms": round(avg_ms, 2),
                "avg_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
                "jsonl_output": str(jsonl_path),
            },
            indent=2,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run survivor detection on camera/video/images.")
    parser.add_argument("--model", type=Path, default=WEIGHTS_DIR / "best.pt")
    parser.add_argument("--source", type=str, required=True, help="Camera index ('0'), video path, or image/dir.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "ultralytics", "ncnn_standalone"])
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for standalone NCNN.")
    parser.add_argument("--flight-id", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "detect")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(run_detection(parse_args()))
