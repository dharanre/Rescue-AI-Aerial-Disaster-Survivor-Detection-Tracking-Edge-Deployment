# Survivor Detection Evaluation Report

- **Model**: `rescue_ai\weights\best.pt`
- **Split (Unseen)**: `test` (1610 images)
- **Image Size**: `640` | **Conf**: `0.21` | **NMS IoU**: `0.45`

## Aggregate Metrics

- **mAP@50**: `0.2457`
- **mAP@50-95**: `0.0886`
- **Precision (operating point)**: `0.6665`
- **Recall (operating point)**: `0.2011`
- **F1 Score (operating point)**: `0.309`
- **Confusion Counts**: TP=`5506`, FP=`2755`, FN=`21876`

## Small-Person Detection Performance

- **Combined Small (<32x32 px) Recall**: `{'matched': 3882, 'total': 24872, 'recall': 0.1561}`
| Scale Bucket | Matched | Total GT | Recall |
|---|---:|---:|---:|
| large | 82 | 95 | 0.8632 |
| medium | 1542 | 2415 | 0.6385 |
| small | 2478 | 6383 | 0.3882 |
| tiny | 1404 | 18489 | 0.0759 |

## Occlusion Performance

| Occlusion | Matched | Total GT | Recall |
|---|---:|---:|---:|
| heavy | 253 | 1593 | 0.1588 |
| none | 3473 | 16033 | 0.2166 |
| partial | 1780 | 9756 | 0.1825 |

## Lighting Performance

| Lighting | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| bright | 39 | 18 | 152 | 0.6842 | 0.2042 | 0.3145 |
| low_light | 443 | 292 | 2897 | 0.6027 | 0.1326 | 0.2174 |
| normal | 5024 | 2445 | 18827 | 0.6726 | 0.2106 | 0.3208 |

- **Sample Annotated Images**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_640_samples\best`
- **Ultralytics Confusion Matrix & PR Curves**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_640_ultralytics\best`