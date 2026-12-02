# Rescue AI — Aerial Disaster Survivor Detection, Tracking & Edge Deployment

A modular computer vision pipeline for aerial survivor detection (Phase 1), multi-frame tracking (Phase 2), NCNN edge export for Raspberry Pi 4, and decoupled auxiliary Phase 3 module interfaces.

> **Important Scope & Safety Notes**
> - **Flight Control Isolation**: AI inference is strictly passive/advisory and never touches Pixhawk motor or flight-control functions. Integration uses structured JSONL packets ([`src/integration.py`](src/integration.py)) ready for downstream Raspberry Pi processing and future ShrikeFi sensor fusion.
> - **Hardware Validation Boundary**: Training, evaluation, NCNN export, and CPU benchmarks below were executed on **Windows 11 (AMD Ryzen 5 7535HS, NVIDIA RTX 3050 Laptop 4 GB VRAM, 16 GB RAM)**. Physical Raspberry Pi 4 hardware was not attached during this run, so Pi 4 deployment is packaged and verified via host 4-thread standalone NCNN emulation, not claimed as physically measured on Pi hardware.
> - **Dataset License**: VisDrone2019-DET and VisDrone2019-MOT are distributed under **CC BY-NC-SA 3.0 (Academic / Non-Commercial Use Only)**.

---

## Project Structure

```text
rescue_ai/
├── configs/
│   ├── dataset_sources.yaml
│   ├── inference_config.yaml
│   ├── visdrone_person.yaml
│   ├── smoke_yolo26n_train_config.yaml
│   └── yolo26n_visdrone_640_train_config.yaml
├── datasets/
│   ├── raw_visdrone/           # Downloaded VisDrone2019-DET zips & extracted raw splits
│   ├── visdrone_person/        # Deduplicated, leakage-checked YOLO `person` dataset
│   └── visdrone_mot_val/       # 3 VisDrone2019-MOT validation sequences (360 frames)
├── deploy/
│   └── pi_install.sh           # Raspberry Pi 4 (ARM64) runtime setup script
├── weights/
│   ├── yolo26n.pt              # Pretrained YOLO26n COCO weights (5.3 MB)
│   ├── best.pt                 # Best trained survivor detector (5.182 MB)
│   ├── best_yolo26n_640.pt     # Backup of 640px trained best weights
│   ├── last.pt                 # Final epoch-30 checkpoint
│   └── best_ncnn_model/        # Exported NCNN FP16 model (4.774 MB)
├── src/
│   ├── data_prepare.py         # Download, audit, deduplicate, sequence-split, YOLO convert
│   ├── train.py                # CUDA training, RAM guard, validation threshold sweep
│   ├── evaluate.py             # Test mAP, confusion counts, scale/occlusion/lighting slices
│   ├── detect.py               # PyTorch / Ultralytics / standalone NCNN detector CLI
│   ├── track.py                # Standalone ByteTrack + Kalman filter + MOT IDF1/MOTA eval
│   ├── export.py               # NCNN FP16 (and optional ONNX) export + parity check
│   ├── pi_benchmark.py         # CPU latency, FPS, RSS RAM, CPU% benchmark
│   ├── integration.py          # Flight-scoped JSONL schema & ShrikeFi sensor packet
│   └── phase3_modules.py       # Phase 3 independent module interfaces (untrained stubs)
├── tests/
│   └── test_pipeline.py        # Unit tests (annotation mapping, ByteTrack, NCNN decode, guards)
├── outputs/                    # Training runs, eval overlays, tracked videos, JSONL outputs
├── reports/                    # Dataset audit, threshold sweep, eval/tracking/benchmark reports
├── requirements_train.txt
├── requirements_pi.txt
└── README.md
```

---

## 1. Environment Setup (Training Machine — Windows 11 + CUDA)

```powershell
uv venv rescue_ai\.venv --python 3.11
uv pip install --python rescue_ai\.venv\Scripts\python.exe torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python rescue_ai\.venv\Scripts\python.exe -r rescue_ai\requirements_train.txt --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
```

Run unit tests:

```powershell
rescue_ai\.venv\Scripts\python.exe -m pytest rescue_ai\tests\test_pipeline.py -v
```

---

## 2. Dataset Preparation & Audit

VisDrone2019-DET (`train`, `val`, `test-dev`) and 3 `VisDrone2019-MOT-val` sequences are downloaded, verified with PIL + OpenCV, deduplicated (MD5 + dHash), checked for zero sequence-ID overlap across splits, and mapped (`pedestrian` + `people` -> class `0: person`).

```powershell
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\data_prepare.py --prepare-mot-val --mot-sequences 3 --mot-max-frames 120
```

| Split | Kept Images | Empty (BG) | Person Boxes | Sequences | Duplicates Removed | Sequence Leakage Removed |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 6,171 | 774 | 99,701 | 184 | 3 | 297 |
| `val` | 547 | 17 | 13,940 | 76 | 1 | 0 |
| `test` | 1,610 | 343 | 27,382 | 61 | 0 | 0 |

- **Zero sequence leakage across splits**: verified `True` (`reports/dataset_audit.json`).
- **Test split scale composition**: 18,489 `tiny` (`<16x16 px`, 67.5%), 6,383 `small` (`16x16..32x32 px`, 23.3%), 2,415 `medium` (8.8%), 95 `large` (0.3%).
- **Test split lighting**: 1,015 `normal`, 581 `low_light`, 14 `bright`.

---

## 3. Training (`YOLO26n` Baseline)

- **Smoke test** (2 epochs, 8% subset):

```powershell
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\train.py --smoke-test --workers 1
```

- **Full training** (30 epochs, `imgsz=640`, `batch=4`, `amp=True`, `workers=1`, `cache=False`, `patience=10`, Albumentations blur/noise/brightness-contrast/coarse-dropout + mosaic/erasing):

```powershell
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\train.py --epochs 30 --imgsz 640 --batch 4 --workers 1 --patience 10 --name yolo26n_visdrone_640
```

- **Validation threshold tuning** (run automatically or standalone via `--tune-only`):

```powershell
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\train.py --tune-only --workers 1
```

**Observed Training & Validation Results (`val`, 547 images / 13,940 boxes):**
- Epoch 1: `mAP@50 = 0.2618`, `mAP@50-95 = 0.0901`
- Epoch 15: `mAP@50 = 0.3837`, `mAP@50-95 = 0.1401`
- Epoch 30 (`best.pt`): **`mAP@50 = 0.4326`**, **`mAP@50-95 = 0.1628`** (`1.72 GB` peak VRAM)
- Optimal validation F1 threshold: **`conf = 0.21`** (`val F1 = 0.4665`; `conf = 0.15` gives `recall = 0.4541`, `precision = 0.4608` for higher-recall sweeps).

---

## 4. Unseen Test Evaluation (`VisDrone2019-DET-test-dev`, 1,610 images, 27,382 person boxes)

```powershell
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\evaluate.py --model rescue_ai\weights\best.pt --split test --imgsz 640 --out-prefix test_640
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\evaluate.py --model rescue_ai\weights\best.pt --split test --imgsz 800 --conf 0.21 --out-prefix test_800_zeroshot
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\evaluate.py --model rescue_ai\weights\best.pt --split test --imgsz 960 --conf 0.21 --out-prefix test_960_zeroshot
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\evaluate.py --model rescue_ai\weights\best_ncnn_model --split test --imgsz 640 --conf 0.21 --out-prefix test_640_ncnn
```

| Model & Resolution | mAP@50 | mAP@50-95 | Precision (conf=0.21) | Recall (conf=0.21) | F1 | Small (16–32px) Recall | Tiny (<16px) Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `best.pt` @ `640px` | 0.2457 | 0.0886 | 0.6665 | 0.2011 | 0.3090 | 0.3882 | 0.0759 |
| `best_ncnn_model` (FP16) @ `640px` | **0.2464** | **0.0891** | **0.6653** | **0.2015** | **0.3093** | **0.3859** | **0.0769** |
| `best.pt` @ `800px` (zero-shot) | 0.2999 | 0.1114 | 0.6573 | 0.2512 | 0.3634 | 0.4572 | 0.1212 |
| `best.pt` @ `960px` (zero-shot) | **0.3411** | **0.1276** | 0.6506 | **0.2937** | **0.4047** | **0.5125** | **0.1626** |

**Condition Breakdown (`best.pt` @ `640px`, `conf=0.21`):**
- **Scale recall**: `large` = `86.32%` (82/95), `medium` = `63.85%` (1,542/2,415), `small` = `38.82%` (2,478/6,383), `tiny` = `7.59%` (1,404/18,489).
- **Occlusion recall**: `none` = `21.66%`, `partial` = `18.25%`, `heavy` = `15.88%`.
- **Lighting F1**: `normal` = `0.3208` (P=0.673, R=0.211), `bright` = `0.3145` (P=0.684, R=0.204), `low_light` = `0.2174` (P=0.603, R=0.133).

---

## 5. Phase 2 — Video Tracking (ByteTrack)

Implemented in [`src/track.py`](src/track.py) using a pure NumPy/SciPy Kalman filter and two-stage ByteTrack IoU matching (`flight_id`-scoped so separate flights never share global IDs).

```powershell
# Evaluate IDF1 & MOTA across 3 VisDrone2019-MOT validation sequences
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\track.py --model rescue_ai\weights\best.pt --mot-eval-dir rescue_ai\datasets\visdrone_mot_val --imgsz 640 --track-high 0.30 --track-low 0.12 --match-thresh 0.25 --min-hits 2 --device 0

# Run standalone NCNN + ByteTrack on video/sequence and save annotated MP4 + JSONL
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\track.py --model rescue_ai\weights\best_ncnn_model --backend ncnn_standalone --source rescue_ai\datasets\visdrone_mot_val\sequences\uav0000086_00000_v --imgsz 640 --track-high 0.30 --track-low 0.12 --min-hits 2 --threads 4 --save-video --fps 15
```

**Measured VisDrone2019-MOT Validation Results (3 sequences, 360 frames, VisDrone ignored-region protocol):**
- **Overall**: **`IDF1 = 0.5573`**, **`MOTA = 0.3593`**, **`MOTP = 0.3018`**, **`Precision = 0.6955`**, **`Recall = 0.6702`**, `IDSW = 228`, `FP = 3,840`, `FN = 4,316`.
- **`uav0000086_00000_v`**: `IDF1 = 0.6894`, `MOTA = 0.5419`, `Precision = 0.8240`, `Recall = 0.6953`, `IDSW = 21` (120 frames, 53 confirmed unique tracks using standalone NCNN @ `7.88 FPS` including video encoding).

---

## 6. NCNN Export & CPU Benchmark

```powershell
# Export to NCNN FP16 and verify parity
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\export.py --weights rescue_ai\weights\best.pt --imgsz 640 --sample-image rescue_ai\datasets\visdrone_person\images\test\0000006_00159_d_0000001.jpg

# CPU benchmark (Detection + ByteTrack)
rescue_ai\.venv\Scripts\python.exe rescue_ai\src\pi_benchmark.py --models rescue_ai\weights\best_ncnn_model rescue_ai\weights\best.pt --imgsz 640 --threads 4 --frames 60
```

**Host CPU Benchmark (AMD Ryzen 5 7535HS, `executed_on_raspberry_pi_hardware: false`):**

| Model | Backend | Size (MB) | Mean Latency (ms) | P95 (ms) | FPS | Peak RSS (MB) | Avg CPU % |
|---|---|---:|---:|---:|---:|---:|---:|
| `best_ncnn_model` | `ncnn_standalone` (4 threads) | **4.774** | 70.97 | 77.42 | 14.09 | **211.5** | **50.7%** |
| `best.pt` | `ultralytics_pt` (all threads) | 5.182 | 61.28 | 81.34 | 16.32 | 608.6 | 88.2% |

---

## 7. Raspberry Pi 4 Deployment Instructions

Copy `rescue_ai/` (excluding `datasets/`, `outputs/`, and `weights/*.pt` if space-constrained — only `weights/best_ncnn_model/` is required on the Pi) to the Raspberry Pi 4 (64-bit Raspberry Pi OS Bookworm/Bullseye recommended):

```bash
cd rescue_ai
bash deploy/pi_install.sh
source .venv_pi/bin/activate

# Benchmark on actual Raspberry Pi 4 hardware
python src/pi_benchmark.py --models weights/best_ncnn_model --imgsz 640 --threads 4 --frames 60

# Live camera (index 0) detection + ByteTrack + JSONL stream
python src/track.py --model weights/best_ncnn_model --backend ncnn_standalone --source 0 --imgsz 640 --track-high 0.25 --track-low 0.12 --min-hits 2 --threads 4
```

---

## 8. Phase 3 — Auxiliary Module Interfaces

[`src/phase3_modules.py`](src/phase3_modules.py) defines decoupled stubs for:
1. `PostureClassifierModule` (`standing`, `sitting`, `lying_down`)
2. `DistressGestureModule` (`raised_arms`, `waving`, `visible_call_for_help`)
3. `ThermalSignatureModule` (`possible_human_heat_signature` — explicitly rejects RGB inputs and enforces single-channel thermal frames)
4. `AudioDistressModule` (`shouting`, `call_for_help`, `tapping`)
5. `DisasterHazardModule` (`fire`, `smoke`, `floodwater`, `rubble`, `collapsed_structure`)

None of these modules are trained because appropriate labelled datasets for those modalities were not present; they raise an explicit error until trained on modality-specific labelled data.

---

## 9. Known Limitations

1. **Tiny/Distant Humans (`<16x16 px`)**: At `640px`, 67.5% of VisDrone `test-dev` boxes are `<16x16 px` and downscale below stride-8 feature resolution (`7.59%` recall). Evaluating at `960px` more than doubles tiny-person recall (`16.26%`) and boosts overall `mAP@50` from `0.2457` to `0.3411`, at higher compute cost on Raspberry Pi 4 CPU.
2. **Low-Light Degradation**: Test F1 drops from `0.3208` (`normal`) to `0.2174` (`low_light`). Nighttime SAR requires actual thermal IR imagery (Phase 3) or dedicated low-light fine-tuning.
3. **Domain Shift to Disaster Scenes**: VisDrone2019 is primarily urban/suburban traffic drone footage with upright pedestrians, not rubble/wilderness/collapsed-structure survivors lying down or partially buried; fine-tuning on HERIDAL, SARD, and project disaster footage is recommended before field deployment.
4. **Pi 4 Hardware Validation Pending**: Benchmark figures above were collected on x86_64 host CPU (`executed_on_raspberry_pi_hardware: false`); run `src/pi_benchmark.py` directly on the Raspberry Pi 4 before finalizing mission frame rates.
