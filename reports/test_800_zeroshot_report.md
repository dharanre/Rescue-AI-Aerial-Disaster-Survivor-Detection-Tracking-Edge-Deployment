# Survivor Detection Evaluation Report

- **Model**: `rescue_ai\weights\best_yolo26n_640.pt`
- **Split (Unseen)**: `test` (1610 images)
- **Image Size**: `800` | **Conf**: `0.21` | **NMS IoU**: `0.45`

## Aggregate Metrics

- **mAP@50**: `0.2999`
- **mAP@50-95**: `0.1114`
- **Precision (operating point)**: `0.6573`
- **Recall (operating point)**: `0.2512`
- **F1 Score (operating point)**: `0.3634`
- **Confusion Counts**: TP=`6877`, FP=`3585`, FN=`20505`

## Small-Person Detection Performance

- **Combined Small (<32x32 px) Recall**: `{'matched': 5159, 'total': 24872, 'recall': 0.2074}`
| Scale Bucket | Matched | Total GT | Recall |
|---|---:|---:|---:|
| large | 77 | 95 | 0.8105 |
| medium | 1641 | 2415 | 0.6795 |
| small | 2918 | 6383 | 0.4572 |
| tiny | 2241 | 18489 | 0.1212 |

## Occlusion Performance

| Occlusion | Matched | Total GT | Recall |
|---|---:|---:|---:|
| heavy | 312 | 1593 | 0.1959 |
| none | 4346 | 16033 | 0.2711 |
| partial | 2219 | 9756 | 0.2274 |

## Lighting Performance

| Lighting | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| bright | 49 | 14 | 142 | 0.7778 | 0.2565 | 0.3858 |
| low_light | 570 | 394 | 2770 | 0.5913 | 0.1707 | 0.2649 |
| normal | 6258 | 3177 | 17593 | 0.6633 | 0.2624 | 0.376 |

- **Sample Annotated Images**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_800_zeroshot_samples\best_yolo26n_640`
- **Ultralytics Confusion Matrix & PR Curves**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\outputs\test_800_zeroshot_ultralytics\best_yolo26n_640`