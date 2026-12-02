"""Structured detection output and decoupled integration interfaces.

This module defines the canonical data schemas emitted by the aerial survivor
detection and tracking pipeline so downstream Raspberry Pi rescue-processing
services (and future ShrikeFi sensor fusion) can consume detections cleanly.

Safety / Architectural Boundary:
    This module is strictly read-only/advisory with respect to drone telemetry
    and NEVER imports, invokes, or modifies Pixhawk motor or flight-control
    functions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Protocol
import uuid


@dataclass(slots=True)
class ShrikeFiSensorPacket:
    """Optional external sensor context from future ShrikeFi hardware.

    All fields are optional and passive. AI inference does not depend on
    Pixhawk state or issue flight commands.
    """

    flight_id: str
    timestamp_sec: float
    altitude_m: float | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    gimbal_pitch_deg: float | None = None
    thermal_frame_ref: str | None = None
    audio_chunk_ref: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DetectionRecord:
    """Single survivor detection/track record for one frame."""

    bbox_xyxy: tuple[float, float, float, float]
    class_id: int
    class_label: str
    confidence: float
    track_id: int | None
    frame_number: int
    timestamp_sec: float
    confirmed: bool = False

    def to_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return {
            "bbox": {
                "x1": round(float(x1), 2),
                "y1": round(float(y1), 2),
                "x2": round(float(x2), 2),
                "y2": round(float(y2), 2),
            },
            "class_label": self.class_label,
            "class_id": int(self.class_id),
            "confidence": round(float(self.confidence), 4),
            "track_id": None if self.track_id is None else int(self.track_id),
            "frame_number": int(self.frame_number),
            "timestamp": round(float(self.timestamp_sec), 4),
            "confirmed": bool(self.confirmed),
        }


@dataclass(slots=True)
class FrameInferencePacket:
    """Per-frame structured output emitted by detection/tracking pipelines.

    Note:
        `track_id` values and `confirmed_person_count` are strictly scoped to
        `flight_id` and must NOT be treated as globally unique identities across
        separate flights or video runs.
    """

    flight_id: str
    frame_number: int
    timestamp_sec: float
    image_width: int
    image_height: int
    inference_ms: float
    detections: list[DetectionRecord]
    confirmed_person_count: int
    active_track_count: int
    model_name: str
    backend: str
    sensor_context: ShrikeFiSensorPacket | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "flight_id": self.flight_id,
            "frame_number": int(self.frame_number),
            "timestamp": round(float(self.timestamp_sec), 4),
            "frame_size": {
                "width": int(self.image_width),
                "height": int(self.image_height),
            },
            "inference_ms": round(float(self.inference_ms), 3),
            "model_name": self.model_name,
            "backend": self.backend,
            "active_track_count": int(self.active_track_count),
            "confirmed_person_count": int(self.confirmed_person_count),
            "detections": [det.to_dict() for det in self.detections],
        }
        if self.sensor_context is not None:
            payload["sensor_context"] = asdict(self.sensor_context)
        return payload


class DetectionConsumer(Protocol):
    """Protocol for downstream rescue-processing or ShrikeFi consumers."""

    def on_frame(self, packet: FrameInferencePacket) -> None:
        """Consume one frame's structured inference packet."""


class JsonlDetectionSink:
    """Writes FrameInferencePacket objects as newline-delimited JSON."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.output_path.open("w", encoding="utf-8")

    def on_frame(self, packet: FrameInferencePacket) -> None:
        self._fp.write(json.dumps(packet.to_dict()) + "\n")

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> "JsonlDetectionSink":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def new_flight_id(prefix: str = "flight") -> str:
    """Generate a unique per-flight identifier to prevent cross-flight ID reuse."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:8]
    return f"{prefix}_{stamp}_{short}"
