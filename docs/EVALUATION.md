# Evaluation

[← Back to README](../README.md)

This page reproduces the SimFoVEDS results of the paper: inference on the test split, the region-aware metrics
(Tables 3 and 4) and the region-wise PSNR. Prepare the dataset as described in [DATASET.md](DATASET.md) first.

## 1. Inference on the test split

```bash
bash eval_x8.sh weights/fove_former_simfoveds.pth     # NUM_GPUS=<n> to change the number of GPUs
```

FP and PC outputs are written to `result_test/<run>/fove-former-geo/img/` and `result_test/<run>/fove-former-gen/img/`.

## 2. Ground truth of the test split

Build the ground-truth directory (symbolic links). Pairs are filtered exactly as the data loader does, and the result
matches [`evaluation/splits/simfoveds_test_pairs.txt`](../evaluation/splits/simfoveds_test_pairs.txt):

```bash
uv run python evaluation/prepare_gt.py --data-root data/SimFoVEDS/city_easy_jpg --split test.txt \
  --out-dir data/eval/city_easy_jpg/gt
```

## 3. Region-aware metrics (Tables 3 and 4)

GeoMask-PSNR, `cPSNR@0.2`, `cSSIM@0.2` and `cLPIPS@0.2` for each output, then a table-style summary:

```bash
for m in fove-former-geo fove-former-gen; do
  uv run python evaluation/evaluation.py \
    --gt-dir data/eval/city_easy_jpg/gt --pred-dir result_test/<run>/$m/img --method $m \
    --output eval_$m.csv
done
uv run python evaluation/summarize.py eval_fove-former-geo.csv eval_fove-former-gen.csv
```

| Task (mask) | Output | GeoMask-PSNR ↑ | cPSNR@0.2 ↑ | cSSIM@0.2 ↑ | cLPIPS@0.2 ↓ |
|:--|:--|:--:|:--:|:--:|:--:|
| FP (raw) | FoVE-Former (FP) | 29.21 | **26.32** | **0.9090** | **0.0956** |
| FP (raw) | FoVE-Former (PC) | **31.92** | 25.22 | 0.9022 | 0.1118 |
| PC (convex) | FoVE-Former (FP) | 25.34 | 25.97 | 0.9145 | 0.1031 |
| PC (convex) | FoVE-Former (PC) | **28.11** | **27.63** | **0.9361** | **0.0915** |

Values are those of the paper. Re-running inference reproduces the per-pair results up to GPU non-determinism.

## 4. Region-wise PSNR

PSNR separately on the overlap (`M_trg ∩ M_ref`) and on the expanded region (`M_FP − M_ref`):

```bash
uv run python evaluation/region_evaluation.py \
  --gt-dir data/eval/city_easy_jpg/gt --pred-dir result_test/<run>/fove-former-geo/img --method fove-former-geo \
  --output region_fove-former-geo.csv
```

| Output | Overlap PSNR ↑ | Expanded PSNR ↑ |
|:--|:--:|:--:|
| FoVE-Former (FP) | 41.99\* | 24.55 |
| FoVE-Former (PC) | 41.98\* | **25.02** |

<sub>\*`I_ref` is pasted into the overlapping region by design, so these values measure reference preservation rather
than alignment quality.</sub>

## Metric definitions

For each pair, the evaluation mask `M_y` (`y` ∈ {FP, PC}) is the union of the task mask (`eval_mask2` for FP,
`eval_convex_mask2` for PC) and the reference footprint `M_ref` (the central 1920x1080 region).

- **GeoMask-PSNR** (`mPSNR` in the CSV): PSNR over the pixels inside `M_y`.
- **Marginally cropped metrics** `cλ@η`: the ground truth is masked by `M_y`, both images are cropped to the bounding
  box of `M_y` enlarged by the margin factor `η` (η/2 of the box size on each side), and the metric is computed over the
  whole crop, so content predicted outside `M_y` is penalized. The paper uses `η = 0.2` (`--margin-ratio`).
- **Region-wise PSNR**: only pixels predicted by the method (non-black) are evaluated, so methods with different output
  footprints are compared under identical masking. `--pred-mask-dir` places outputs that are near the input resolution
  on the 7424x4176 canvas.

## File naming and options

- Predictions are read as `<scene id>_<frame id>.png` and ground truth as `<scene id>_<frame id>.jpg`
  (e.g. `00451_000030`).
- `--device cpu` runs LPIPS without a GPU.
- Run each script with `--help` for all options.
