# Survivor Detection Evaluation Report

- **Model**: `rescue_ai\weights\best.pt`
- **Split (Unseen)**: `test` (1610 images)
- **Image Size**: `960` | **Conf**: `0.21` | **NMS IoU**: `0.45`

## Aggregate Metrics

- **mAP@50**: `0.3411`
- **mAP@50-95**: `0.1276`
- **Precision (operating point)**: `0.6506`
- **Recall (operating point)**: `0.2937`
- **F1 Score (operating point)**: `0.4047`
- **Confusion Counts**: TP=`8041`, FP=`4318`, FN=`19341`

## Small-Person Detection Performance

- **Combined Small (<32x32 px) Recall**: `{'matched': 6278, 'total': 24872, 'recall': 0.2524}`
| Scale Bucket | Matched | Total GT | Recall |
|---|---:|---:|---:|
| large | 78 | 95 | 0.8211 |
| medium | 1685 | 2415 | 0.6977 |
| small | 3271 | 6383 | 0.5125 |
| tiny | 3007 | 18489 | 0.1626 |

## Occlusion Performance

| Occlusion | Matched | Total GT | Recall |
|---|---:|---:|---:|
| heavy | 322 | 1593 | 0.2021 |
| none | 5133 | 16033 | 0.3202 |
| partial | 2586 | 9756 | 0.2651 |

## Lighting Performance

| Lighting | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| bright | 50 | 26 | 141 | 0.6579 | 0.2618 | 0.3745 |
| low_light | 667 | 455 | 2673 | 0.5945 | 0.1997 | 0.299 |
| normal | 7324 | 3837 | 16527 | 0.6562 | 0.3071 | 0.4184 |

- **Sample Annotated Images**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_960_zeroshot_samples\best`
- **Ultralytics Confusion Matrix & PR Curves**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_960_zeroshot_ultralytics\best`