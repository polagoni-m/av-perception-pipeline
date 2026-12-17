# Same-seed re-run of the 10%-label fine-tunes

The 9 fine-tuning runs at 10% labels (random / ImageNet / SimCLR init, seeds 0-2) were run a second time with the same command, seed, code and SimCLR checkpoint (`scripts/ssl_finetune_det.py ... --fraction 0.1 --steps 1200`), on the same RTX 4050 Laptop GPU. The JSON files in this folder are the re-runs; the originals are in `../finetune/`.

Car AP|R40 Moderate (%):

| run | AP@0.7 original | AP@0.7 re-run | diff | AP@0.5 original | AP@0.5 re-run | diff |
|---|---:|---:|---:|---:|---:|---:|
| imagenet_f0.1_s0 | 46.45 | 42.67 | -3.78 | 83.76 | 81.96 | -1.79 |
| imagenet_f0.1_s1 | 45.51 | 45.57 | +0.06 | 79.25 | 79.62 | +0.36 |
| imagenet_f0.1_s2 | 47.38 | 47.90 | +0.52 | 84.35 | 83.19 | -1.16 |
| random_f0.1_s0 | 11.74 | 11.29 | -0.44 | 38.31 | 38.96 | +0.66 |
| random_f0.1_s1 | 5.54 | 7.07 | +1.53 | 28.40 | 27.87 | -0.53 |
| random_f0.1_s2 | 11.97 | 10.74 | -1.23 | 39.04 | 39.60 | +0.56 |
| simclr_full_f0.1_s0 | 22.80 | 24.19 | +1.39 | 43.90 | 43.08 | -0.82 |
| simclr_full_f0.1_s1 | 23.33 | 24.20 | +0.87 | 45.88 | 49.05 | +3.17 |
| simclr_full_f0.1_s2 | 22.43 | 22.86 | +0.43 | 44.94 | 46.58 | +1.64 |

Cell means (mean ± sample std over the 3 seeds):

| init | AP@0.7 original | AP@0.7 re-run | AP@0.5 original | AP@0.5 re-run |
|---|---:|---:|---:|---:|
| imagenet | 46.4 ± 0.9 | 45.4 ± 2.6 | 82.5 ± 2.8 | 81.6 ± 1.8 |
| random | 9.7 ± 3.6 | 9.7 ± 2.3 | 35.3 ± 5.9 | 35.5 ± 6.6 |
| simclr_full | 22.9 ± 0.5 | 23.8 ± 0.8 | 44.9 ± 1.0 | 46.2 ± 3.0 |

The runs are not bit-reproducible: `cudnn.benchmark`, fp16 autocast and non-deterministic CUDA kernels in the backward pass change the result of a run with the same seed. The ranking random < SimCLR < ImageNet and the 10%-label conclusions do not change.
