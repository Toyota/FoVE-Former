# SimFoVEDS Dataset

[← Back to README](../README.md)

SimFoVEDS (Synthetic FoVE Dataset) is rendered with the City Sample environment of Unreal Engine 5. Each
sample contains a reference image `I_ref` and a target image `I_trg` (1920x1080), and the ground-truth expanded image
`I_src` (7424x4176), taken from the same pose as `I_ref` with a wider field of view, together with masks of the regions
that `I_trg` actually observes.

The dataset contains 50,000 rendered sets (500 scenes x 100 frames). Pairs whose views do not overlap or whose
projected points fall outside the canvas are excluded, which leaves 44,683 valid pairs:

| Split | Pairs |
|:--|--:|
| Train | 35,642 |
| Validation | 4,518 |
| Test | 4,523 |
| **Total** | **44,683** |

## Download

SimFoVEDS is hosted on [🤗 Hugging Face](https://huggingface.co/datasets/YukiKondoVision/SimFoVEDS) as one `tar.gz` archive per scene (about 1.2 TB in total, about
2.4 GB per scene). Download, verify and extract it to `data/SimFoVEDS/`:

```bash
uv run hf download YukiKondoVision/SimFoVEDS --repo-type dataset --local-dir SimFoVEDS_archives
(cd SimFoVEDS_archives && sha256sum -c SHA256SUMS)
mkdir -p data/SimFoVEDS
for f in SimFoVEDS_archives/city_easy_jpg/*.tar.gz; do tar -xzf "$f" -C data/SimFoVEDS; done
cp SimFoVEDS_archives/city_easy_jpg/*.txt data/SimFoVEDS/city_easy_jpg/
```

To evaluate on the test split only (scenes 00451-00500, about 120 GB), download only those archives:

```bash
uv run hf download YukiKondoVision/SimFoVEDS --repo-type dataset --local-dir SimFoVEDS_archives \
  --include "city_easy_jpg/*.txt" --include SHA256SUMS $(printf -- "--include city_easy_jpg/%05d.tar.gz " $(seq 451 500))
```

With a partial download, `sha256sum -c --ignore-missing SHA256SUMS` checks only the files present.

SimFoVEDS is released under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license for
non-commercial use.

## Directory layout

```text
data/SimFoVEDS/
└── city_easy_jpg/
    ├── train.txt / val.txt / test.txt  # scene splits
    └── <scene id>/                     # e.g. 00001
        ├── overlap_ratio.csv
        ├── input1/                     # I_ref (reference camera)
        │   ├── rgb/  depth/  config.json
        ├── input2/                     # I_trg (target camera)
        │   ├── rgb/  depth/  optflowgt/  optflow_maskgt/  config.json
        └── gt/                         # I_src (same pose as I_ref, expanded FoV)
            ├── rgb/  depth/  config.json
            ├── eval_mask2/             # M_trg: target-side valid mask (FP task)
            └── eval_convex_mask2/      # convex-hull mask (PC task)
```

Frames are identified as `<scene id>_<frame id>` (e.g. `00451_000030`).

## Correspondence to the paper

| Directory | Paper | Description |
|:--|:--|:--|
| `input1/` | `I_ref` | Reference camera |
| `input2/` | `I_trg` | Target camera. `optflowgt/` and `optflow_maskgt/` hold the ground-truth warp used for supervision. |
| `gt/` | `I_src` | Source camera: same pose as `I_ref`, expanded FoV; ground truth |
| `gt/eval_mask2/` | `M_trg` | Target-side valid mask; `M_FP = M_trg ∪ M_ref` |
| `gt/eval_convex_mask2/` | — | Convex hull of the valid mask, used for the PC task (`M_PC`) |

`M_ref` is the central 1920x1080 region of the canvas where `I_ref` is placed.

## Dataset configuration

The data loader reads the paths from `configs/dataset/`:

| Config | Used for |
|:--|:--|
| `simis_only_city_easy_efficient.yaml` | Training (train / val splits) |
| `simis_only_city_easy_efficient_test.yaml` | Test-split inference (`eval_x8.sh`) |

Edit the `path` entries in these files if you place the dataset elsewhere.
