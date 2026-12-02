"""Dataset download, validation, deduplication, leakage-free splitting, and YOLO conversion.

Prepares VisDrone2019-DET (and optional custom aerial footage) into a unified
single-class `person` dataset in YOLO format, while preserving per-instance
occlusion, scale, and lighting metadata for fine-grained evaluation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any
import urllib.request
import zipfile

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT_DIR / "datasets"
CONFIGS_DIR = ROOT_DIR / "configs"
REPORTS_DIR = ROOT_DIR / "reports"

VISDRONE_ASSETS = {
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
    "test-dev": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip",
}

VISDRONE_CLASSES = {
    0: "ignored_regions",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}

HUMAN_CATEGORY_IDS = {1, 2}  # pedestrian, people -> unified class 0 ('person')
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _download_range_part(url: str, start: int, end: int, part_path: Path, max_retries: int) -> None:
    import time

    expected = end - start + 1
    for attempt in range(1, max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing >= expected:
            return
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "RescueAI-DataPrep/1.0",
                "Range": f"bytes={start + existing}-{end}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, part_path.open("ab") as f:
                while True:
                    buf = resp.read(512 * 1024)
                    if not buf:
                        break
                    f.write(buf)
            if part_path.stat().st_size >= expected:
                return
        except Exception as exc:
            if attempt == max_retries:
                raise
            time.sleep(min(10, attempt * 2))


def download_file(url: str, dest: Path, max_retries: int = 8, num_parts: int = 6) -> None:
    """Download a file with multi-stream HTTP Range resume and retry support."""
    from concurrent.futures import ThreadPoolExecutor
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already downloaded: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    print(f"[download] {url} -> {dest}")
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "RescueAI-DataPrep/1.0"})
    total = 0
    accept_ranges = ""
    final_url = url
    try:
        with urllib.request.urlopen(head_req, timeout=30) as resp:
            final_url = resp.url
            total = int(resp.headers.get("Content-Length") or 0)
            accept_ranges = str(resp.headers.get("Accept-Ranges", ""))
    except Exception:
        pass

    if num_parts > 1 and total > 10 * 1024 * 1024 and "bytes" in accept_ranges.lower():
        chunk_size = total // num_parts
        ranges = []
        for i in range(num_parts):
            s = i * chunk_size
            e = (total - 1) if i == num_parts - 1 else ((i + 1) * chunk_size - 1)
            ranges.append((s, e, dest.with_suffix(f"{dest.suffix}.part{i}")))
        with ThreadPoolExecutor(max_workers=num_parts) as pool:
            futs = [pool.submit(_download_range_part, final_url, s, e, p, max_retries) for s, e, p in ranges]
            last_pct = -10
            while not all(f.done() for f in futs):
                done_bytes = sum(p.stat().st_size if p.exists() else 0 for _, _, p in ranges)
                pct = int(done_bytes * 100 / total)
                if pct >= last_pct + 10:
                    print(f"  ... {dest.name}: {pct}% ({done_bytes / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
                    last_pct = pct
                time.sleep(5)
            for f in futs:
                f.result()
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        with tmp_dest.open("wb") as out_f:
            for _, _, p in ranges:
                with p.open("rb") as in_f:
                    while True:
                        buf = in_f.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
                p.unlink()
        tmp_dest.replace(dest)
        print(f"[ok] Downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        existing = tmp_dest.stat().st_size if tmp_dest.exists() else 0
        headers = {"User-Agent": "RescueAI-DataPrep/1.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status != 206:
                    existing = 0
                    mode = "wb"
                else:
                    mode = "ab" if existing > 0 else "wb"

                content_len = int(resp.headers.get("Content-Length") or 0)
                resp_total = existing + content_len if content_len > 0 else 0
                downloaded = existing
                last_pct = int(downloaded * 100 / resp_total) if resp_total > 0 else -10

                with tmp_dest.open(mode) as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if resp_total > 0:
                            pct = int(downloaded * 100 / resp_total)
                            if pct >= last_pct + 10:
                                print(
                                    f"  ... {dest.name}: {pct}% ({downloaded / 1e6:.1f}/{resp_total / 1e6:.1f} MB)"
                                )
                                last_pct = pct

            if resp_total == 0 or tmp_dest.stat().st_size >= resp_total:
                tmp_dest.replace(dest)
                print(f"[ok] Downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
                return
        except Exception as exc:
            print(f"[warn] Attempt {attempt}/{max_retries} failed for {dest.name}: {exc}")
            if attempt == max_retries:
                raise
            time.sleep(min(15, attempt * 2))

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")


def extract_zip(zip_path: Path, extract_to: Path) -> Path:
    """Extract a zip archive if target directory is missing or empty."""
    expected_dir = extract_to / zip_path.stem
    if expected_dir.exists() and any(expected_dir.iterdir()):
        print(f"[skip] Already extracted: {expected_dir}")
        return expected_dir
    print(f"[extract] {zip_path.name} -> {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    return expected_dir


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> str:
    """Compute difference hash (dHash) for near-duplicate image detection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def compute_md5(file_path: Path) -> str:
    h = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_sequence_id(image_stem: str) -> str:
    """Extract source sequence/video identifier from VisDrone or custom filename."""
    parts = image_stem.split("_")
    if len(parts) >= 2 and parts[0].isdigit():
        return parts[0]
    if len(parts) >= 2:
        return "_".join(parts[:-1])
    return image_stem


def classify_lighting(image_bgr: np.ndarray) -> tuple[str, float]:
    """Classify frame lighting condition using mean luminance (V channel / grayscale)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    if mean_luma < 75.0:
        return "low_light", mean_luma
    if mean_luma > 180.0:
        return "bright", mean_luma
    return "normal", mean_luma


def classify_scale(width_px: float, height_px: float) -> str:
    """Classify object pixel scale using COCO/aerial-inspired area thresholds."""
    area = width_px * height_px
    if area < 16 * 16:
        return "tiny"
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def validate_and_read_image(img_path: Path) -> tuple[bool, int, int, np.ndarray | None, str]:
    """Verify image integrity via PIL and OpenCV decode."""
    try:
        with Image.open(img_path) as im:
            im.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, 0, 0, None, f"pil_verify_failed: {exc}"

    img = cv2.imread(str(img_path))
    if img is None or img.size == 0:
        return False, 0, 0, None, "cv2_imread_failed"
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return False, w, h, None, f"image_too_small: {w}x{h}"
    return True, w, h, img, ""


def parse_visdrone_annotation(
    ann_path: Path, img_w: int, img_h: int
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Parse VisDrone annotation text file into human records and raw category counts."""
    raw_counts: Counter[str] = Counter()
    human_boxes: list[dict[str, Any]] = []

    if not ann_path.exists():
        return human_boxes, raw_counts

    with ann_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rstrip(",").split(",")
            if len(parts) < 8:
                continue
            try:
                x, y, bw, bh = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                score = int(float(parts[4]))
                cat_id = int(float(parts[5]))
                truncation = int(float(parts[6]))
                occlusion = int(float(parts[7]))
            except ValueError:
                continue

            cat_name = VISDRONE_CLASSES.get(cat_id, f"unknown_{cat_id}")
            raw_counts[cat_name] += 1

            if cat_id not in HUMAN_CATEGORY_IDS:
                continue
            if score == 0:
                continue

            x1 = max(0.0, min(float(img_w), x))
            y1 = max(0.0, min(float(img_h), y))
            x2 = max(0.0, min(float(img_w), x + bw))
            y2 = max(0.0, min(float(img_h), y + bh))
            clamped_w = x2 - x1
            clamped_h = y2 - y1
            if clamped_w < 2.0 or clamped_h < 2.0:
                continue

            xc = ((x1 + x2) / 2.0) / img_w
            yc = ((y1 + y2) / 2.0) / img_h
            nw = clamped_w / img_w
            nh = clamped_h / img_h

            human_boxes.append(
                {
                    "class_id": 0,
                    "original_category": cat_name,
                    "yolo": (xc, yc, nw, nh),
                    "xyxy": (x1, y1, x2, y2),
                    "width_px": clamped_w,
                    "height_px": clamped_h,
                    "scale_bucket": classify_scale(clamped_w, clamped_h),
                    "truncation": truncation,
                    "occlusion": occlusion,
                }
            )

    return human_boxes, raw_counts


def prepare_visdrone_person(
    raw_root: Path,
    out_root: Path,
    download: bool = True,
    splits_to_process: tuple[str, ...] = ("train", "val", "test-dev"),
    include_empty_images: bool = True,
    copy_mode: str = "hardlink_or_copy",
) -> dict[str, Any]:
    """Download, audit, deduplicate, prevent leakage, and write YOLO person dataset."""
    zips_dir = raw_root / "zips"
    extracted_dirs: dict[str, Path] = {}

    for split_key in splits_to_process:
        url = VISDRONE_ASSETS[split_key]
        zip_path = zips_dir / f"VisDrone2019-DET-{split_key}.zip"
        if download:
            download_file(url, zip_path)
        if not zip_path.exists() and not (raw_root / f"VisDrone2019-DET-{split_key}").exists():
            raise FileNotFoundError(
                f"Missing {zip_path} and extracted folder. Run with download=True."
            )
        if zip_path.exists():
            extracted_dirs[split_key] = extract_zip(zip_path, raw_root)
        else:
            extracted_dirs[split_key] = raw_root / f"VisDrone2019-DET-{split_key}"

    # Canonical output split names: train -> train, val -> val, test-dev -> test
    split_name_map = {"train": "train", "val": "val", "test-dev": "test"}

    # Clean old output labels/images metadata if re-running cleanly
    for canonical in split_name_map.values():
        (out_root / "images" / canonical).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / canonical).mkdir(parents=True, exist_ok=True)

    seen_md5: dict[str, str] = {}
    seen_dhash: dict[str, str] = {}
    split_sequences: dict[str, set[str]] = defaultdict(set)

    # First pass across splits in priority order: test -> val -> train so test/val stay protected
    priority_order = [s for s in ("test-dev", "val", "train") if s in extracted_dirs]

    audit: dict[str, Any] = {
        "dataset": "VisDrone2019-DET -> Unified Person",
        "license": "CC BY-NC-SA 3.0 (Academic / Non-Commercial Use Only)",
        "splits": {},
        "leakage_checks": {},
        "duplicates_removed": [],
        "corrupted_removed": [],
    }
    metadata_records: dict[str, dict[str, Any]] = {}

    # Track sequences reserved by higher-priority splits to guarantee zero sequence leakage.
    reserved_sequences: dict[str, str] = {}

    for raw_split in priority_order:
        canonical = split_name_map[raw_split]
        src_dir = extracted_dirs[raw_split]
        images_dir = src_dir / "images"
        anns_dir = src_dir / "annotations"

        image_files = sorted(
            [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        )

        raw_cat_counts: Counter[str] = Counter()
        scale_counts: Counter[str] = Counter()
        occlusion_counts: Counter[str] = Counter()
        lighting_counts: Counter[str] = Counter()

        kept_images = 0
        empty_images = 0
        total_person_boxes = 0
        skipped_corrupted = 0
        skipped_duplicates = 0
        skipped_seq_leakage = 0

        for img_path in image_files:
            ok, img_w, img_h, img_bgr, err = validate_and_read_image(img_path)
            if not ok or img_bgr is None:
                skipped_corrupted += 1
                audit["corrupted_removed"].append(
                    {"split": canonical, "file": img_path.name, "reason": err}
                )
                continue

            md5 = compute_md5(img_path)
            dhash = compute_dhash(img_bgr)
            if md5 in seen_md5 or dhash in seen_dhash:
                skipped_duplicates += 1
                audit["duplicates_removed"].append(
                    {
                        "split": canonical,
                        "file": img_path.name,
                        "duplicate_of": seen_md5.get(md5) or seen_dhash.get(dhash),
                    }
                )
                continue

            seq_id = extract_sequence_id(img_path.stem)
            if seq_id in reserved_sequences and reserved_sequences[seq_id] != canonical:
                skipped_seq_leakage += 1
                continue

            seen_md5[md5] = f"{canonical}/{img_path.name}"
            seen_dhash[dhash] = f"{canonical}/{img_path.name}"
            split_sequences[canonical].add(seq_id)

            ann_path = anns_dir / f"{img_path.stem}.txt"
            human_boxes, img_raw_counts = parse_visdrone_annotation(ann_path, img_w, img_h)
            raw_cat_counts.update(img_raw_counts)

            if not include_empty_images and not human_boxes:
                continue

            lighting_bucket, mean_luma = classify_lighting(img_bgr)
            lighting_counts[lighting_bucket] += 1

            dst_img = out_root / "images" / canonical / img_path.name
            dst_lbl = out_root / "labels" / canonical / f"{img_path.stem}.txt"

            if not dst_img.exists():
                if copy_mode == "hardlink_or_copy":
                    try:
                        dst_img.hardlink_to(img_path)
                    except OSError:
                        shutil.copy2(img_path, dst_img)
                else:
                    shutil.copy2(img_path, dst_img)

            yolo_lines = []
            for box in human_boxes:
                xc, yc, nw, nh = box["yolo"]
                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                scale_counts[box["scale_bucket"]] += 1
                occ_label = {0: "none", 1: "partial", 2: "heavy"}.get(
                    box["occlusion"], f"occ_{box['occlusion']}"
                )
                occlusion_counts[occ_label] += 1

            dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            kept_images += 1
            if not human_boxes:
                empty_images += 1
            total_person_boxes += len(human_boxes)

            metadata_records[f"{canonical}/{img_path.name}"] = {
                "split": canonical,
                "sequence_id": seq_id,
                "width": img_w,
                "height": img_h,
                "lighting": lighting_bucket,
                "mean_luma": round(mean_luma, 2),
                "boxes": [
                    {
                        "xyxy": [round(v, 2) for v in b["xyxy"]],
                        "scale_bucket": b["scale_bucket"],
                        "occlusion": b["occlusion"],
                        "truncation": b["truncation"],
                        "original_category": b["original_category"],
                    }
                    for b in human_boxes
                ],
            }

        for seq_id in split_sequences[canonical]:
            reserved_sequences.setdefault(seq_id, canonical)

        audit["splits"][canonical] = {
            "source_split": raw_split,
            "source_images_found": len(image_files),
            "kept_images": kept_images,
            "images_without_person": empty_images,
            "total_person_boxes": total_person_boxes,
            "unique_sequences": len(split_sequences[canonical]),
            "skipped_corrupted": skipped_corrupted,
            "skipped_duplicates": skipped_duplicates,
            "skipped_sequence_leakage": skipped_seq_leakage,
            "raw_category_counts": dict(raw_cat_counts),
            "person_scale_counts": dict(scale_counts),
            "person_occlusion_counts": dict(occlusion_counts),
            "lighting_counts": dict(lighting_counts),
        }

    # Verify zero sequence overlap across final splits
    split_names = list(split_sequences.keys())
    overlaps: dict[str, list[str]] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            shared = sorted(split_sequences[s1] & split_sequences[s2])
            if shared:
                overlaps[f"{s1}_vs_{s2}"] = shared
    audit["leakage_checks"] = {
        "sequence_overlaps": overlaps,
        "zero_sequence_leakage": len(overlaps) == 0,
    }

    # Write Ultralytics dataset YAML
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    yaml_cfg = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "person"},
    }
    yaml_path = CONFIGS_DIR / "visdrone_person.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")

    (REPORTS_DIR / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "visdrone_metadata.json").write_text(
        json.dumps(metadata_records), encoding="utf-8"
    )
    write_audit_markdown(audit, REPORTS_DIR / "dataset_audit.md", yaml_path)
    return audit


def write_audit_markdown(audit: dict[str, Any], out_md: Path, yaml_path: Path) -> None:
    lines = [
        "# Dataset Audit Report",
        "",
        f"- **Dataset**: {audit['dataset']}",
        f"- **License**: {audit['license']}",
        f"- **YOLO Config**: `{yaml_path}`",
        f"- **Zero sequence leakage across splits**: `{audit['leakage_checks']['zero_sequence_leakage']}`",
        "",
        "## Split Summary",
        "",
        "| Split | Kept Images | Empty (BG) Images | Person Boxes | Unique Sequences | Corrupted Removed | Duplicates Removed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name in ("train", "val", "test"):
        info = audit["splits"].get(split_name)
        if not info:
            continue
        lines.append(
            f"| {split_name} | {info['kept_images']} | {info['images_without_person']} | "
            f"{info['total_person_boxes']} | {info['unique_sequences']} | "
            f"{info['skipped_corrupted']} | {info['skipped_duplicates']} |"
        )

    lines.extend(["", "## Scale, Occlusion & Lighting Distribution (Person Boxes / Frames)", ""])
    for split_name in ("train", "val", "test"):
        info = audit["splits"].get(split_name)
        if not info:
            continue
        lines.append(f"### `{split_name}`")
        lines.append(f"- Raw VisDrone categories: `{info['raw_category_counts']}`")
        lines.append(f"- Person scale buckets: `{info['person_scale_counts']}`")
        lines.append(f"- Person occlusion levels: `{info['person_occlusion_counts']}`")
        lines.append(f"- Frame lighting conditions: `{info['lighting_counts']}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


VISDRONE_MOT_VAL_URL = (
    "https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT/resolve/main/VisDrone2019-MOT-val.zip"
)


class HttpRangeFile:
    """Read-only seekable file-like wrapper over an HTTP Range-capable URL for selective zip extraction."""

    def __init__(self, url: str, chunk_cache_bytes: int = 256 * 1024) -> None:
        self.url = url
        self.pos = 0
        self.chunk_cache_bytes = chunk_cache_bytes
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "RescueAI-MOT/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
        self._buf = b""
        self._buf_start = 0

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n == 0:
            return b""

        if self._buf_start <= self.pos and (self.pos + n) <= (self._buf_start + len(self._buf)):
            rel = self.pos - self._buf_start
            data = self._buf[rel : rel + n]
            self.pos += len(data)
            return data

        fetch_len = max(n, self.chunk_cache_bytes)
        end = min(self.size - 1, self.pos + fetch_len - 1)
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "RescueAI-MOT/1.0", "Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            chunk = resp.read()
        self._buf_start = self.pos
        self._buf = chunk
        data = chunk[:n]
        self.pos += len(data)
        return data


def prepare_visdrone_mot_subset(
    out_dir: Path,
    num_sequences: int = 3,
    max_frames_per_seq: int = 120,
    url: str = VISDRONE_MOT_VAL_URL,
) -> dict[str, Any]:
    """Selectively extract genuine VisDrone2019-MOT validation sequences via HTTP Range."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_out = out_dir / "annotations"
    seq_out = out_dir / "sequences"
    ann_out.mkdir(parents=True, exist_ok=True)
    seq_out.mkdir(parents=True, exist_ok=True)

    print(f"[mot] Inspecting remote MOT archive index: {url}")
    with zipfile.ZipFile(HttpRangeFile(url), "r") as zf:
        names = zf.namelist()
        ann_files = sorted(
            n for n in names if "/annotations/" in n and n.endswith(".txt")
        )
        seq_frames: dict[str, list[str]] = defaultdict(list)
        for n in names:
            if "/sequences/" in n and n.lower().endswith((".jpg", ".jpeg", ".png")):
                parts = n.split("/")
                seq_idx = parts.index("sequences") + 1
                if seq_idx < len(parts) - 1:
                    seq_frames[parts[seq_idx]].append(n)

        # Pick sequences with substantial pedestrian/people ground-truth annotations
        candidates: list[tuple[int, str, str]] = []
        for ann_member in ann_files:
            seq_name = Path(ann_member).stem
            if seq_name not in seq_frames:
                continue
            raw_txt = zf.read(ann_member).decode("utf-8", errors="ignore")
            person_rows = 0
            for line in raw_txt.splitlines():
                p = line.strip().rstrip(",").split(",")
                if len(p) >= 8 and p[6] != "0" and p[7] in ("1", "2"):
                    person_rows += 1
            if person_rows > 50:
                candidates.append((person_rows, seq_name, ann_member))

        candidates.sort(reverse=True)
        chosen = candidates[:num_sequences]
        extracted_summary: dict[str, Any] = {}

        for person_rows, seq_name, ann_member in chosen:
            dst_ann = ann_out / f"{seq_name}.txt"
            if not dst_ann.exists():
                dst_ann.write_bytes(zf.read(ann_member))

            dst_seq_dir = seq_out / seq_name
            dst_seq_dir.mkdir(parents=True, exist_ok=True)
            frames = sorted(seq_frames[seq_name])[:max_frames_per_seq]
            print(f"[mot] Extracting {seq_name}: {len(frames)} frames ({person_rows} person boxes)")
            for member in frames:
                target_file = dst_seq_dir / Path(member).name
                if not target_file.exists():
                    target_file.write_bytes(zf.read(member))
            extracted_summary[seq_name] = {
                "frames_extracted": len(frames),
                "person_annotations": person_rows,
            }

    return {"mot_root": str(out_dir), "sequences": extracted_summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare VisDrone aerial person dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATASETS_DIR / "raw_visdrone",
        help="Directory to store downloaded VisDrone zips and raw extracted folders.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATASETS_DIR / "visdrone_person",
        help="Output YOLO-formatted dataset directory.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip downloading and use existing archives/folders in --raw-dir.",
    )
    parser.add_argument(
        "--exclude-empty",
        action="store_true",
        help="Exclude images with zero person boxes (default keeps them as hard negatives).",
    )
    parser.add_argument(
        "--prepare-mot-val",
        action="store_true",
        help="Also fetch genuine VisDrone2019-MOT validation sequences for tracking IDF1/MOTA eval.",
    )
    parser.add_argument("--mot-sequences", type=int, default=3)
    parser.add_argument("--mot-max-frames", type=int, default=120)
    args = parser.parse_args()

    audit = prepare_visdrone_person(
        raw_root=args.raw_dir,
        out_root=args.out_dir,
        download=not args.no_download,
        include_empty_images=not args.exclude_empty,
    )
    print(json.dumps(audit["splits"], indent=2))
    print(f"Leakage check passed: {audit['leakage_checks']['zero_sequence_leakage']}")

    if args.prepare_mot_val:
        mot_summary = prepare_visdrone_mot_subset(
            out_dir=DATASETS_DIR / "visdrone_mot_val",
            num_sequences=args.mot_sequences,
            max_frames_per_seq=args.mot_max_frames,
        )
        print(json.dumps(mot_summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
