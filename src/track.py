"""Lightweight ByteTrack multi-object tracker, video runner, and IDF1/MOTA evaluator.

Features:
- Pure NumPy + SciPy Kalman Filter + two-stage ByteTrack IoU matching (Pi-friendly)
- Per-flight ID scoping (`flight_id`) so separate flights never share global IDs
- Temporary occlusion recovery (`max_time_lost` buffer)
- Confirmation logic (`min_hits`) to suppress transient false positives and produce
  a reliable `confirmed_person_count`
- MOT evaluation (IDF1, MOTA, IDSW, FP, FN) on MOT-format / VisDrone-MOT sequences
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from detect import draw_detections, iter_source_frames, load_detector
from evaluate import box_iou_matrix
from integration import DetectionRecord, FrameInferencePacket, JsonlDetectionSink, new_flight_id

ROOT_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT_DIR / "weights"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORTS_DIR = ROOT_DIR / "reports"


def xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, aspect_ratio, h]."""
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0]) + w * 0.5
    cy = float(box[1]) + h * 0.5
    return np.array([cx, cy, w / h, h], dtype=np.float32)


def xyah_to_xyxy(state: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, aspect_ratio, h, ...] to [x1, y1, x2, y2]."""
    cx, cy, a, h = float(state[0]), float(state[1]), float(state[2]), max(1.0, float(state[3]))
    w = max(1.0, a * h)
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)


class KalmanBoxTracker:
    """Constant-velocity 8D Kalman filter for bounding boxes in (cx, cy, a, h) space."""

    def __init__(self, bbox_xyxy: np.ndarray) -> None:
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.H[i, i] = 1.0

        self.x = np.zeros((8,), dtype=np.float32)
        self.x[:4] = xyxy_to_xyah(bbox_xyxy)

        self.P = np.diag([10.0, 10.0, 1.0, 10.0, 100.0, 100.0, 10.0, 100.0]).astype(np.float32)
        self.Q = np.diag([1.0, 1.0, 0.05, 1.0, 0.25, 0.25, 0.01, 0.25]).astype(np.float32)
        self.R = np.diag([1.0, 1.0, 0.1, 1.0]).astype(np.float32)

    def predict(self) -> np.ndarray:
        if self.x[3] + self.x[7] <= 0:
            self.x[7] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.xyxy

    def update(self, bbox_xyxy: np.ndarray) -> None:
        z = xyxy_to_xyah(bbox_xyxy)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_mat = np.eye(8, dtype=np.float32)
        self.P = (I_mat - K @ self.H) @ self.P

    @property
    def xyxy(self) -> np.ndarray:
        return xyah_to_xyxy(self.x)


@dataclass
class STrack:
    track_id: int
    kf: KalmanBoxTracker
    score: float
    class_id: int
    hits: int = 1
    time_since_update: int = 0
    confirmed: bool = False

    @property
    def xyxy(self) -> np.ndarray:
        return self.kf.xyxy


class ByteTracker:
    """Two-stage ByteTrack association for aerial person tracking within a single flight."""

    def __init__(
        self,
        flight_id: str | None = None,
        track_high_thresh: float = 0.30,
        track_low_thresh: float = 0.10,
        match_thresh: float = 0.20,
        second_match_thresh: float = 0.15,
        max_time_lost: int = 30,
        min_hits: int = 3,
    ) -> None:
        self.flight_id = flight_id or new_flight_id("track")
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.match_thresh = match_thresh
        self.second_match_thresh = second_match_thresh
        self.max_time_lost = max_time_lost
        self.min_hits = min_hits

        self._next_id = 1
        self.tracks: list[STrack] = []
        self.confirmed_unique_ids: set[int] = set()

    def _associate(
        self, tracks: list[STrack], det_boxes: np.ndarray, iou_thresh: float
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or len(det_boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(det_boxes)))

        track_boxes = np.stack([t.xyxy for t in tracks], axis=0)
        iou = box_iou_matrix(track_boxes, det_boxes)
        cost = 1.0 - iou
        row_idx, col_idx = linear_sum_assignment(cost)

        matches: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(det_boxes)))

        for r, c in zip(row_idx, col_idx):
            if iou[r, c] >= iou_thresh:
                matches.append((int(r), int(c)))
                unmatched_tracks.discard(int(r))
                unmatched_dets.discard(int(c))

        return matches, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(
        self, boxes_xyxy: np.ndarray, scores: np.ndarray, class_ids: np.ndarray
    ) -> list[STrack]:
        """Update tracker state for one frame and return currently visible active tracks."""
        for tr in self.tracks:
            tr.kf.predict()
            tr.time_since_update += 1

        if len(boxes_xyxy) > 0:
            high_mask = scores >= self.track_high_thresh
            low_mask = (scores >= self.track_low_thresh) & (~high_mask)
        else:
            high_mask = np.zeros((0,), dtype=bool)
            low_mask = np.zeros((0,), dtype=bool)

        high_boxes = boxes_xyxy[high_mask]
        high_scores = scores[high_mask]
        high_cids = class_ids[high_mask]

        low_boxes = boxes_xyxy[low_mask]
        low_scores = scores[low_mask]
        low_cids = class_ids[low_mask]

        # Stage 1: match all active/lost tracks against high-confidence detections
        matches_1, unmatched_tr_idx, unmatched_high_idx = self._associate(
            self.tracks, high_boxes, iou_thresh=self.match_thresh
        )
        for ti, di in matches_1:
            tr = self.tracks[ti]
            tr.kf.update(high_boxes[di])
            tr.score = float(high_scores[di])
            tr.class_id = int(high_cids[di])
            tr.hits += 1
            tr.time_since_update = 0
            if tr.hits >= self.min_hits:
                tr.confirmed = True
                self.confirmed_unique_ids.add(tr.track_id)

        # Stage 2: match remaining recently-seen tracks against low-confidence detections (occlusion recovery)
        candidate_tr_idx = [ti for ti in unmatched_tr_idx if self.tracks[ti].time_since_update <= 5]
        candidate_tracks = [self.tracks[ti] for ti in candidate_tr_idx]
        matches_2, _, _ = self._associate(
            candidate_tracks, low_boxes, iou_thresh=self.second_match_thresh
        )
        for local_ti, di in matches_2:
            tr = candidate_tracks[local_ti]
            tr.kf.update(low_boxes[di])
            tr.score = float(low_scores[di])
            tr.class_id = int(low_cids[di])
            tr.hits += 1
            tr.time_since_update = 0
            if tr.hits >= self.min_hits:
                tr.confirmed = True
                self.confirmed_unique_ids.add(tr.track_id)

        # Initialize new tracks for unmatched high-confidence detections
        for di in unmatched_high_idx:
            new_tr = STrack(
                track_id=self._next_id,
                kf=KalmanBoxTracker(high_boxes[di]),
                score=float(high_scores[di]),
                class_id=int(high_cids[di]),
                hits=1,
                time_since_update=0,
                confirmed=(self.min_hits <= 1),
            )
            if new_tr.confirmed:
                self.confirmed_unique_ids.add(new_tr.track_id)
            self._next_id += 1
            self.tracks.append(new_tr)

        # Prune expired tracks
        self.tracks = [tr for tr in self.tracks if tr.time_since_update <= self.max_time_lost]

        # Return tracks updated on this frame
        return [tr for tr in self.tracks if tr.time_since_update == 0]


def run_tracking(args: argparse.Namespace) -> int:
    detector, backend_name = load_detector(
        args.model, imgsz=args.imgsz, device=args.device, backend=args.backend, num_threads=args.threads
    )
    flight_id = args.flight_id or new_flight_id("flight")
    tracker = ByteTracker(
        flight_id=flight_id,
        track_high_thresh=args.track_high,
        track_low_thresh=args.track_low,
        match_thresh=args.match_thresh,
        max_time_lost=args.max_lost,
        min_hits=args.min_hits,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{flight_id}_tracks.jsonl"

    writer: cv2.VideoWriter | None = None
    frame_count = 0
    total_ms = 0.0

    with JsonlDetectionSink(jsonl_path) as sink:
        for frame_idx, ts_sec, frame in iter_source_frames(args.source):
            t0 = __import__("time").perf_counter()
            boxes, scores, cls_ids = detector.predict_frame(
                frame, conf=args.track_low, iou=args.iou
            )
            active_tracks = tracker.update(boxes, scores, cls_ids)
            inf_ms = (__import__("time").perf_counter() - t0) * 1000.0
            total_ms += inf_ms

            det_records = [
                DetectionRecord(
                    bbox_xyxy=tuple(float(v) for v in tr.xyxy),  # type: ignore[arg-type]
                    class_id=tr.class_id,
                    class_label=detector.class_names.get(tr.class_id, "person"),
                    confidence=tr.score,
                    track_id=tr.track_id,
                    frame_number=frame_idx,
                    timestamp_sec=ts_sec,
                    confirmed=tr.confirmed,
                )
                for tr in active_tracks
            ]

            packet = FrameInferencePacket(
                flight_id=flight_id,
                frame_number=frame_idx,
                timestamp_sec=ts_sec,
                image_width=frame.shape[1],
                image_height=frame.shape[0],
                inference_ms=inf_ms,
                detections=det_records,
                confirmed_person_count=len(tracker.confirmed_unique_ids),
                active_track_count=len(det_records),
                model_name=str(args.model.name),
                backend=backend_name,
            )
            sink.on_frame(packet)

            if args.save_video:
                vis = draw_detections(frame, det_records)
                hud = (
                    f"Flight: {flight_id[:18]} | Active: {len(det_records)} | "
                    f"Confirmed Unique: {len(tracker.confirmed_unique_ids)} | {inf_ms:.1f}ms"
                )
                cv2.putText(vis, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                if writer is None:
                    out_vid = out_dir / f"{flight_id}_tracked.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_vid), fourcc, args.fps, (frame.shape[1], frame.shape[0]))
                writer.write(vis)

            frame_count += 1
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

    if writer is not None:
        writer.release()

    avg_ms = total_ms / max(1, frame_count)
    summary = {
        "flight_id": flight_id,
        "frames_processed": frame_count,
        "confirmed_unique_persons": len(tracker.confirmed_unique_ids),
        "avg_pipeline_ms": round(avg_ms, 2),
        "avg_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "jsonl_output": str(jsonl_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


def evaluate_mot_sequences(
    model_path: Path,
    mot_root: Path,
    imgsz: int = 640,
    conf_high: float = 0.30,
    conf_low: float = 0.10,
    match_thresh: float = 0.20,
    min_hits: int = 3,
    confirmed_only: bool = True,
    device: str = "cpu",
    max_sequences: int = 0,
    max_frames_per_seq: int = 0,
) -> dict[str, Any]:
    """Evaluate ByteTracker using `motmetrics` (IDF1, MOTA, IDSW) on VisDrone-MOT sequences."""
    import motmetrics as mm

    detector, _ = load_detector(model_path, imgsz=imgsz, device=device)
    seq_dirs = sorted(
        p for p in (mot_root / "sequences").iterdir() if p.is_dir()
    ) if (mot_root / "sequences").exists() else sorted(p for p in mot_root.iterdir() if p.is_dir())

    if max_sequences > 0:
        seq_dirs = seq_dirs[:max_sequences]

    accs: list[Any] = []
    names: list[str] = []
    ann_root = mot_root / "annotations"
    ignored_filtered_total = 0

    for seq_dir in seq_dirs:
        ann_file = ann_root / f"{seq_dir.name}.txt"
        if not ann_file.exists():
            ann_file = seq_dir / "gt" / "gt.txt"
        if not ann_file.exists():
            continue

        # Parse VisDrone-MOT / MOTChallenge annotations: frame,id,x,y,w,h,score,cat,trunc,occ
        gt_by_frame: dict[int, list[tuple[int, list[float]]]] = {}
        ignored_by_frame: dict[int, list[list[float]]] = {}
        for line in ann_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().rstrip(",").split(",")
            if len(parts) < 8:
                continue
            frame_id = int(float(parts[0]))
            obj_id = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            score = int(float(parts[6]))
            cat = int(float(parts[7]))
            if w < 2 or h < 2:
                continue
            if cat == 0:
                ignored_by_frame.setdefault(frame_id, []).append([x, y, x + w, y + h])
                continue
            if cat not in (1, 2) or score == 0:
                continue
            gt_by_frame.setdefault(frame_id, []).append((obj_id, [x, y, x + w, y + h]))

        imgs = sorted(
            p for p in seq_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if max_frames_per_seq > 0:
            imgs = imgs[:max_frames_per_seq]

        tracker = ByteTracker(
            flight_id=new_flight_id(seq_dir.name),
            track_high_thresh=conf_high,
            track_low_thresh=conf_low,
            match_thresh=match_thresh,
            min_hits=min_hits,
        )
        acc = mm.MOTAccumulator(auto_id=True)

        for idx, img_p in enumerate(imgs, start=1):
            frame = cv2.imread(str(img_p))
            if frame is None:
                continue
            frame_num = int(img_p.stem) if img_p.stem.isdigit() else idx
            boxes, scores, cls_ids = detector.predict_frame(frame, conf=conf_low, iou=0.45)
            active = tracker.update(boxes, scores, cls_ids)
            if confirmed_only:
                active = [tr for tr in active if tr.confirmed]

            gt_items = gt_by_frame.get(frame_num, [])
            gt_ids = [item[0] for item in gt_items]
            gt_boxes = np.asarray([item[1] for item in gt_items], dtype=np.float32).reshape(-1, 4)

            # Exclude tracks falling inside VisDrone ignored_regions per VisDrone-MOT protocol
            ign_boxes = np.asarray(ignored_by_frame.get(frame_num, []), dtype=np.float32).reshape(-1, 4)
            if len(ign_boxes) > 0 and active:
                filtered_active: list[STrack] = []
                for tr in active:
                    bx = tr.xyxy
                    area = max(1.0, float((bx[2] - bx[0]) * (bx[3] - bx[1])))
                    ix1 = np.maximum(bx[0], ign_boxes[:, 0])
                    iy1 = np.maximum(bx[1], ign_boxes[:, 1])
                    ix2 = np.minimum(bx[2], ign_boxes[:, 2])
                    iy2 = np.minimum(bx[3], ign_boxes[:, 3])
                    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                    if float(np.max(inter / area)) >= 0.5:
                        ignored_filtered_total += 1
                        continue
                    filtered_active.append(tr)
                active = filtered_active

            pred_ids = [tr.track_id for tr in active]
            pred_boxes = np.asarray([tr.xyxy for tr in active], dtype=np.float32).reshape(-1, 4)

            if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                iou_mat = box_iou_matrix(gt_boxes, pred_boxes)
                dist_mat = np.where(iou_mat >= 0.5, 1.0 - iou_mat, np.nan)
            else:
                dist_mat = np.empty((len(gt_ids), len(pred_ids)), dtype=np.float32)

            acc.update(gt_ids, pred_ids, dist_mat)

        accs.append(acc)
        names.append(seq_dir.name)

    if not accs:
        raise RuntimeError(f"No valid MOT sequences with annotations found under {mot_root}")

    mh = mm.metrics.create()
    summary_df = mh.compute_many(
        accs,
        metrics=["idf1", "mota", "motp", "precision", "recall", "num_switches", "num_false_positives", "num_misses"],
        names=names,
        generate_overall=True,
    )
    overall = summary_df.loc["OVERALL"].to_dict()
    result = {
        "model": str(model_path),
        "imgsz": imgsz,
        "conf_high": conf_high,
        "conf_low": conf_low,
        "min_hits": min_hits,
        "confirmed_only": confirmed_only,
        "ignored_region_tracks_excluded": ignored_filtered_total,
        "sequences_evaluated": names,
        "overall": {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v) for k, v in overall.items()},
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "tracking_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (REPORTS_DIR / "tracking_eval.md").write_text(
        "# Tracking Evaluation Report\n\n" + summary_df.to_markdown() + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ByteTrack aerial tracking or MOT evaluation.")
    parser.add_argument("--model", type=Path, default=WEIGHTS_DIR / "best.pt")
    parser.add_argument("--source", type=str, default=None, help="Camera, video file, or frame folder.")
    parser.add_argument("--mot-eval-dir", type=Path, default=None, help="Optional MOT dataset dir for IDF1/MOTA eval.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--track-high", type=float, default=0.30)
    parser.add_argument("--track-low", type=float, default=0.10)
    parser.add_argument("--match-thresh", type=float, default=0.20)
    parser.add_argument("--max-lost", type=int, default=30)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "ultralytics", "ncnn_standalone"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--flight-id", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "track")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-sequences", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mot_eval_dir is not None:
        res = evaluate_mot_sequences(
            model_path=args.model,
            mot_root=args.mot_eval_dir,
            imgsz=args.imgsz,
            conf_high=args.track_high,
            conf_low=args.track_low,
            match_thresh=args.match_thresh,
            min_hits=args.min_hits,
            device=args.device,
            max_sequences=args.max_sequences,
            max_frames_per_seq=args.max_frames,
        )
        print(json.dumps(res, indent=2))
        return 0
    if not args.source:
        raise ValueError("Provide --source for tracking or --mot-eval-dir for MOT evaluation.")
    return run_tracking(args)


if __name__ == "__main__":
    sys.exit(main())
