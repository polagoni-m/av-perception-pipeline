# SSL study: data summary

Written by `scripts/ssl_prepare.py`. Frames are KITTI raw camera 2 (`image_02`).

| drive | role | frames |
|---|---|---:|
| 2011_09_26_drive_0001_sync | pretraining only (unlabelled) | 36 |
| 2011_09_26_drive_0005_sync | pretraining only (unlabelled) | 52 |
| 2011_09_26_drive_0009_sync | downstream train (+ pretraining) | 222 |
| 2011_09_26_drive_0011_sync | pretraining only (unlabelled) | 78 |
| 2011_09_26_drive_0013_sync | pretraining only (unlabelled) | 48 |
| 2011_09_26_drive_0014_sync | downstream test (never used for pretraining) | 157 |
| 2011_09_26_drive_0015_sync | pretraining only (unlabelled) | 99 |
| 2011_09_26_drive_0017_sync | downstream train (+ pretraining) | 57 |
| 2011_09_26_drive_0018_sync | pretraining only (unlabelled) | 90 |
| 2011_09_26_drive_0019_sync | pretraining only (unlabelled) | 161 |
| 2011_09_26_drive_0022_sync | pretraining only (unlabelled) | 267 |
| 2011_09_26_drive_0023_sync | downstream train (+ pretraining) | 237 |
| 2011_09_26_drive_0028_sync | pretraining only (unlabelled) | 144 |
| 2011_09_26_drive_0032_sync | downstream test (never used for pretraining) | 195 |
| 2011_09_26_drive_0035_sync | pretraining only (unlabelled) | 44 |
| 2011_09_26_drive_0036_sync | pretraining only (unlabelled) | 268 |
| 2011_09_26_drive_0039_sync | downstream test (never used for pretraining) | 198 |
| 2011_09_26_drive_0051_sync | pretraining only (unlabelled) | 146 |
| 2011_09_26_drive_0056_sync | pretraining only (unlabelled) | 98 |
| 2011_09_26_drive_0057_sync | pretraining only (unlabelled) | 121 |
| 2011_09_26_drive_0059_sync | pretraining only (unlabelled) | 125 |
| 2011_09_26_drive_0061_sync | pretraining only (unlabelled) | 235 |
| 2011_09_26_drive_0064_sync | pretraining only (unlabelled) | 190 |
| 2011_09_26_drive_0070_sync | pretraining only (unlabelled) | 140 |
| 2011_09_26_drive_0084_sync | pretraining only (unlabelled) | 128 |
| 2011_09_26_drive_0086_sync | pretraining only (unlabelled) | 236 |
| 2011_09_26_drive_0087_sync | pretraining only (unlabelled) | 243 |
| 2011_09_26_drive_0091_sync | pretraining only (unlabelled) | 114 |
| 2011_09_26_drive_0093_sync | downstream train (+ pretraining) | 217 |
| 2011_09_26_drive_0095_sync | pretraining only (unlabelled) | 90 |
| 2011_09_26_drive_0096_sync | pretraining only (unlabelled) | 159 |
| 2011_09_26_drive_0101_sync | pretraining only (unlabelled) | 312 |
| 2011_09_26_drive_0104_sync | pretraining only (unlabelled) | 104 |
| 2011_09_26_drive_0106_sync | pretraining only (unlabelled) | 76 |
| 2011_09_26_drive_0117_sync | pretraining only (unlabelled) | 220 |

Projected 2D tracklet boxes (all occlusion / truncation levels, before difficulty filtering):

| split | frames | Car | Van | Truck | Pedestrian | Cyclist | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 733 | 4600 | 333 | 49 | 133 | 77 | 127 |
| test | 550 | 1665 | 281 | 50 | 80 | 43 | 41 |

Pretraining pool (all frames outside the test drives): **4757 frames**. Total cached: 5307.
