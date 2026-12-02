# CPU Inference & Tracking Benchmark Report

- **Platform**: `Windows-10-10.0.26200-SP0` (`AMD64`)
- **Executed on Raspberry Pi hardware**: `False`
- **Logical/Physical CPUs**: `12` / `6`

| Model | Backend | Size (MB) | Mean Latency (ms) | P95 (ms) | FPS | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| `best_ncnn_model` | ncnn_standalone | 4.774 | 70.97 | 77.42 | 14.09 | 211.5 |
| `best.pt` | ultralytics_pt | 5.182 | 61.28 | 81.34 | 16.32 | 608.6 |
