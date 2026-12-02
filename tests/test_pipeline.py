"""Unit tests for Rescue AI preprocessing, tracking, integration, and Phase 3 guards."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_prepare import classify_scale, parse_visdrone_annotation
from detect import StandaloneNCNNDetector
from evaluate import box_iou_matrix, compute_prf
from integration import DetectionRecord, FrameInferencePacket, JsonlDetectionSink, new_flight_id
from phase3_modules import ThermalSignatureModule
from track import ByteTracker


def test_visdrone_person_mapping_and_filtering(tmp_path: Path) -> None:
    ann = tmp_path / "sample.txt"
    ann.write_text(
        "\n".join(
            [
                "10,20,30,40,1,1,0,0",  # pedestrian -> person (0)
                "50,60,20,35,1,2,0,1",  # people -> person (0), partial occlusion
                "100,100,80,50,1,4,0,0",  # car -> excluded
                "15,15,25,25,0,0,0,0",  # ignored region -> excluded
                "0,0,1,1,1,1,0,0",  # too small (<2px) -> excluded
            ]
        ),
        encoding="utf-8",
    )
    boxes, raw_counts = parse_visdrone_annotation(ann, img_w=200, img_h=200)
    assert len(boxes) == 2
    assert all(b["class_id"] == 0 for b in boxes)
    assert raw_counts["pedestrian"] == 2
    assert raw_counts["people"] == 1
    assert raw_counts["car"] == 1
    assert raw_counts["ignored_regions"] == 1
    assert classify_scale(10, 10) == "tiny"
    assert classify_scale(20, 20) == "small"
    assert classify_scale(50, 50) == "medium"
    assert classify_scale(120, 120) == "large"


def test_bytetrack_confirms_and_handles_temporary_occlusion() -> None:
    tracker = ByteTracker(flight_id="flight_test_1", min_hits=3, max_time_lost=5)
    box_a = np.array([[100.0, 100.0, 130.0, 160.0]], dtype=np.float32)
    scores_hi = np.array([0.85], dtype=np.float32)
    cids = np.array([0], dtype=np.int32)

    # 3 consecutive detections confirm the track
    for step in range(3):
        shifted = box_a + step * 2.0
        active = tracker.update(shifted, scores_hi, cids)
    assert len(active) == 1
    assert active[0].confirmed is True
    assert len(tracker.confirmed_unique_ids) == 1
    tid = active[0].track_id

    # 2 frames of temporary full occlusion (no detections)
    assert tracker.update(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)) == []
    assert tracker.update(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)) == []

    # Reappears with low confidence (0.18 < track_high=0.30, >= track_low=0.10)
    reappeared = tracker.update(box_a + 10.0, np.array([0.18], dtype=np.float32), cids)
    assert len(reappeared) == 1
    assert reappeared[0].track_id == tid
    assert len(tracker.confirmed_unique_ids) == 1


def test_separate_flights_have_isolated_track_ids() -> None:
    t1 = ByteTracker(flight_id=new_flight_id("a"), min_hits=1)
    t2 = ByteTracker(flight_id=new_flight_id("b"), min_hits=1)
    assert t1.flight_id != t2.flight_id
    det = np.array([[10.0, 10.0, 30.0, 40.0]], dtype=np.float32)
    r1 = t1.update(det, np.array([0.9], np.float32), np.array([0], np.int32))
    r2 = t2.update(det, np.array([0.9], np.float32), np.array([0], np.int32))
    assert r1[0].track_id == 1 and r2[0].track_id == 1


def test_ncnn_decode_both_end2end_and_dense_heads() -> None:
    dummy = object.__new__(StandaloneNCNNDetector)
    # End2end (300, 6) format: [x1, y1, x2, y2, conf, cls]
    e2e = np.zeros((10, 6), dtype=np.float32)
    e2e[0] = [10, 20, 40, 80, 0.72, 0]
    e2e[1] = [50, 50, 70, 90, 0.12, 0]
    boxes, scores, cids = dummy._decode_output(e2e, conf=0.25, iou=0.45)
    assert len(boxes) == 1
    assert np.isclose(scores[0], 0.72)
    assert cids[0] == 0

    # Dense (5, 4) format: [cx, cy, w, h, cls0_score]
    dense = np.array(
        [
            [25.0, 25.0, 10.0, 20.0, 0.80],
            [26.0, 26.0, 10.0, 20.0, 0.65],  # overlapping duplicate suppressed by NMS
            [80.0, 80.0, 12.0, 24.0, 0.15],  # below conf
        ],
        dtype=np.float32,
    ).T
    d_boxes, d_scores, d_cids = dummy._decode_output(dense, conf=0.25, iou=0.45)
    assert len(d_boxes) == 1
    assert np.isclose(d_scores[0], 0.80)


def test_integration_jsonl_and_thermal_guard(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "out.jsonl"
    fid = new_flight_id("unit")
    with JsonlDetectionSink(jsonl_file) as sink:
        pkt = FrameInferencePacket(
            flight_id=fid,
            frame_number=0,
            timestamp_sec=0.0,
            image_width=640,
            image_height=480,
            inference_ms=12.5,
            detections=[
                DetectionRecord(
                    bbox_xyxy=(1.0, 2.0, 20.0, 40.0),
                    class_id=0,
                    class_label="person",
                    confidence=0.91,
                    track_id=1,
                    frame_number=0,
                    timestamp_sec=0.0,
                    confirmed=True,
                )
            ],
            confirmed_person_count=1,
            active_track_count=1,
            model_name="yolo26n",
            backend="ncnn_standalone",
        )
        sink.on_frame(pkt)

    parsed = json.loads(jsonl_file.read_text(encoding="utf-8").strip())
    assert parsed["flight_id"] == fid
    assert parsed["confirmed_person_count"] == 1
    assert parsed["detections"][0]["bbox"] == {"x1": 1.0, "y1": 2.0, "x2": 20.0, "y2": 40.0}

    thermal = ThermalSignatureModule()
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        thermal.predict(rgb, is_thermal_sensor=False)
    with pytest.raises(ValueError):
        thermal.predict(rgb, is_thermal_sensor=True)
    ir = np.zeros((64, 64), dtype=np.float32)
    with pytest.raises(RuntimeError):
        thermal.predict(ir, is_thermal_sensor=True)


def test_iou_and_prf_helpers() -> None:
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float32)
    iou = box_iou_matrix(a, b)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 50.0 / 150.0)
    m = compute_prf(tp=8, fp=2, fn=2)
    assert m["precision"] == 0.8
    assert m["recall"] == 0.8
    assert m["f1"] == 0.8
