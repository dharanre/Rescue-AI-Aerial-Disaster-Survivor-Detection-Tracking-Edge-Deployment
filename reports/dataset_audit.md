# Dataset Audit Report

- **Dataset**: VisDrone2019-DET -> Unified Person
- **License**: CC BY-NC-SA 3.0 (Academic / Non-Commercial Use Only)
- **YOLO Config**: `C:\Users\giridharan\Downloads\ai model1\rescue_ai\configs\visdrone_person.yaml`
- **Zero sequence leakage across splits**: `True`

## Split Summary

| Split | Kept Images | Empty (BG) Images | Person Boxes | Unique Sequences | Corrupted Removed | Duplicates Removed |
|---|---:|---:|---:|---:|---:|---:|
| train | 6171 | 774 | 99701 | 184 | 0 | 3 |
| val | 547 | 17 | 13940 | 76 | 0 | 1 |
| test | 1610 | 343 | 27382 | 61 | 0 | 0 |

## Scale, Occlusion & Lighting Distribution (Person Boxes / Frames)

### `train`
- Raw VisDrone categories: `{'ignored_regions': 8191, 'car': 138034, 'people': 24873, 'van': 23943, 'truck': 12069, 'motor': 27840, 'bicycle': 9644, 'tricycle': 4284, 'awning-tricycle': 3064, 'pedestrian': 74831, 'others': 1413, 'bus': 5770}`
- Person scale buckets: `{'small': 38381, 'tiny': 44959, 'medium': 15987, 'large': 374}`
- Person occlusion levels: `{'none': 54021, 'partial': 38835, 'heavy': 6845}`
- Frame lighting conditions: `{'normal': 4681, 'low_light': 1439, 'bright': 51}`

### `val`
- Raw VisDrone categories: `{'car': 14063, 'motor': 4878, 'people': 5116, 'pedestrian': 8824, 'awning-tricycle': 530, 'tricycle': 1045, 'bicycle': 1287, 'ignored_regions': 1378, 'truck': 750, 'van': 1975, 'others': 32, 'bus': 251}`
- Person scale buckets: `{'small': 5999, 'medium': 1560, 'tiny': 6353, 'large': 28}`
- Person occlusion levels: `{'partial': 6794, 'none': 6323, 'heavy': 823}`
- Frame lighting conditions: `{'normal': 519, 'low_light': 19, 'bright': 9}`

### `test`
- Raw VisDrone categories: `{'car': 28074, 'pedestrian': 21006, 'others': 265, 'truck': 2659, 'motor': 5845, 'van': 5771, 'ignored_regions': 2180, 'awning-tricycle': 599, 'people': 6376, 'bicycle': 1302, 'tricycle': 530, 'bus': 2940}`
- Person scale buckets: `{'tiny': 18489, 'small': 6383, 'medium': 2415, 'large': 95}`
- Person occlusion levels: `{'none': 16033, 'heavy': 1593, 'partial': 9756}`
- Frame lighting conditions: `{'normal': 1015, 'low_light': 581, 'bright': 14}`
