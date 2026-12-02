# Survivor Detection Evaluation Report

- **Model**: `rescue_ai\weights\best_ncnn_model`
- **Split (Unseen)**: `test` (1610 images)
- **Image Size**: `640` | **Conf**: `0.21` | **NMS IoU**: `0.45`

## Aggregate Metrics

- **mAP@50**: `0.2464`
- **mAP@50-95**: `0.0891`
- **Precision (operating point)**: `0.6653`
- **Recall (operating point)**: `0.2015`
- **F1 Score (operating point)**: `0.3093`
- **Confusion Counts**: TP=`5517`, FP=`2775`, FN=`21865`

## Small-Person Detection Performance

- **Combined Small (<32x32 px) Recall**: `{'matched': 3884, 'total': 24872, 'recall': 0.1562}`
| Scale Bucket | Matched | Total GT | Recall |
|---|---:|---:|---:|
| large | 81 | 95 | 0.8526 |
| medium | 1552 | 2415 | 0.6427 |
| small | 2463 | 6383 | 0.3859 |
| tiny | 1421 | 18489 | 0.0769 |

## Occlusion Performance

| Occlusion | Matched | Total GT | Recall |
|---|---:|---:|---:|
| heavy | 252 | 1593 | 0.1582 |
| none | 3479 | 16033 | 0.217 |
| partial | 1786 | 9756 | 0.1831 |

## Lighting Performance

| Lighting | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| bright | 38 | 20 | 153 | 0.6552 | 0.199 | 0.3052 |
| low_light | 445 | 286 | 2895 | 0.6088 | 0.1332 | 0.2186 |
| normal | 5034 | 2469 | 18817 | 0.6709 | 0.2111 | 0.3211 |

- **Sample Annotated Images**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_640_ncnn_samples\best_ncnn_model`
- **Ultralytics Confusion Matrix & PR Curves**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_640_ncnn_ultralytics\best_ncnn_model`