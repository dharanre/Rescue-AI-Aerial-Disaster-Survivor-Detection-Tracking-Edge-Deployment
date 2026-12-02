"""CPU inference & tracking benchmark for Raspberry Pi 4 and host validation.

Measures:
- Latency (mean, median, p95 ms/frame)
- Throughput (FPS)
- Process RSS memory usage and peak memory delta (MB)
- CPU utilization (%)
- Model disk footprint (MB)
- End-to-end Detection + ByteTrack pipeline speed

Explicitly records platform architecture (`x86_64`/`AMD64` vs `aarch64`) so
desktop CPU benchmarks are never misrepresented as physical Raspberry Pi 4 runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import cv2
import numpy as np
import psutil

from detect import load_detector
from track import ByteTracker

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT_DIR / "datasets"
WEIGHTS_DIR = ROOT_DIR / "weights"
REPORTS_DIR = ROOT_DIR / "reports"


def get_model_size_mb(model_path: Path) -> float:
    if model_path.is_file():
        return round(model_path.stat().st_size / (1024 * 1024), 3)
    return round(sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file()) / (1024 * 1024), 3)


def benchmark_model(
    model_path: Path,
    images_dir: Path | None,
    imgsz: int = 640,
    backend: str = "auto",
    threads: int = 4,
    warmup: int = 5,
    num_frames: int = 50,
    with_tracking: bool = True,
) -> dict[str, Any]:
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    detector, resolved_backend = load_detector(
        model_path, imgsz=imgsz, device="cpu", backend=backend, num_threads=threads
    )
    rss_loaded_mb = proc.memory_info().rss / (1024 * 1024)

    frames: list[np.ndarray] = []
    if images_dir is not None and images_dir.exists():
        # Keep a small rotating frame buffer in RAM so RSS reflects inference/tracking, not dataset preloading.
        img_paths = sorted(
            p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )[: min(5, max(1, num_frames))]
        for p in img_paths:
            im = cv2.imread(str(p))
            if im is not None:
                frames.append(im)

    if not frames:
        # Fallback to fixed synthetic frame if no image dir was supplied
        frames = [np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)]

    tracker = ByteTracker(flight_id="benchmark") if with_tracking else None

    for i in range(warmup):
        detector.predict_frame(frames[i % len(frames)], conf=0.25, iou=0.45)

    latencies_ms: list[float] = []
    cpu_samples: list[float] = []
    rss_peak_mb = rss_loaded_mb
    psutil.cpu_percent(interval=None)

    for i in range(num_frames):
        frame = frames[i % len(frames)]
        t0 = time.perf_counter()
        boxes, scores, cls_ids = detector.predict_frame(frame, conf=0.25, iou=0.45)
        if tracker is not None:
            tracker.update(boxes, scores, cls_ids)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        rss_now = proc.memory_info().rss / (1024 * 1024)
        if rss_now > rss_peak_mb:
            rss_peak_mb = rss_now
        if i % 10 == 9:
            cpu_samples.append(psutil.cpu_percent(interval=None))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "model": str(model_path),
        "backend": resolved_backend,
        "imgsz": imgsz,
        "threads": threads,
        "with_tracking": with_tracking,
        "frames_benchmarked": num_frames,
        "model_size_mb": get_model_size_mb(model_path),
        "mean_latency_ms": round(mean_ms, 2),
        "median_latency_ms": round(float(np.median(arr)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "rss_before_mb": round(rss_before_mb, 1),
        "rss_after_load_mb": round(rss_loaded_mb, 1),
        "rss_peak_mb": round(rss_peak_mb, 1),
        "avg_system_cpu_pct": round(float(np.mean(cpu_samples)) if cpu_samples else psutil.cpu_percent(interval=None), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark survivor detection & tracking on CPU.")
    parser.add_argument(
        "--models",
        type=Path,
        nargs="+",
        default=[WEIGHTS_DIR / "best_ncnn_model"],
        help="One or more model paths (.pt, .onnx, or _ncnn_model dir).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DATASETS_DIR / "visdrone_person" / "images" / "test",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()

    machine = platform.machine().lower()
    is_pi = "aarch64" in machine or "arm" in machine
    env_info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "executed_on_raspberry_pi_hardware": is_pi,
    }

    results = []
    for m_path in args.models:
        if not m_path.exists():
            print(f"[skip] Model not found: {m_path}")
            continue
        res = benchmark_model(
            model_path=m_path,
            images_dir=args.images_dir if args.images_dir.exists() else None,
            imgsz=args.imgsz,
            threads=args.threads,
            num_frames=args.frames,
            with_tracking=not args.no_tracking,
        )
        results.append(res)

    payload = {"environment": env_info, "benchmarks": results}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "benchmark_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# CPU Inference & Tracking Benchmark Report",
        "",
        f"- **Platform**: `{env_info['platform']}` (`{env_info['machine']}`)",
        f"- **Executed on Raspberry Pi hardware**: `{env_info['executed_on_raspberry_pi_hardware']}`",
        f"- **Logical/Physical CPUs**: `{env_info['cpu_cores_logical']}` / `{env_info['cpu_cores_physical']}`",
        "",
        "| Model | Backend | Size (MB) | Mean Latency (ms) | P95 (ms) | FPS | Peak RSS (MB) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| `{Path(r['model']).name}` | {r['backend']} | {r['model_size_mb']} | "
            f"{r['mean_latency_ms']} | {r['p95_latency_ms']} | {r['fps']} | {r['rss_peak_mb']} |"
        )
    (REPORTS_DIR / "benchmark_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
