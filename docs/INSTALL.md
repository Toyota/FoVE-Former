# Installation

[← Back to README](../README.md)

## Environment

FoVE uses [uv](https://docs.astral.sh/uv/) to manage the Python environment. The lock file pins all dependencies,
including a CUDA build of PyTorch.

```bash
git clone https://github.com/Toyota/FoVE-Former.git
cd FoVE-Former
uv sync --frozen                      # add `--extra wandb` for Weights & Biases logging
```

## DCNv3 CUDA operator

FoVE-Former uses the DCNv3 operator from [InternImage](https://github.com/OpenGVLab/InternImage). Build it with the CUDA
compiler (`nvcc`), listing the compute capabilities of your GPUs in `TORCH_CUDA_ARCH_LIST`
(e.g. `8.6` for RTX 30xx / A6000, `8.9` for RTX 40xx, `9.0` for H100):

```bash
TORCH_CUDA_ARCH_LIST="8.6;9.0" uv pip install --no-build-isolation ./model/module/dcnv3/ops_dcnv3
```

> [!NOTE]
> `uv sync` removes packages that are not in the lock file, including DCNv3. Run scripts with `uv run` (which does not
> re-sync), or rebuild DCNv3 after running `uv sync` again.

## Pretrained weights

**Third-party weights.** FoVE-Former is initialized from DINOv2 and the RoMa decoder. Download them from their official
sources into `pretrain_weight/`:

```bash
uv run python scripts/download_pretrained.py
```

**FoVE-Former.**

| Model | Training data | Download | SHA-256 |
|:--|:--|:--:|:--|
| FoVE-Former (FP + PC) | SimFoVEDS (train) | [🤗 Hugging Face](https://huggingface.co/YukiKondoVision/FoVE-Former) | `03148535c666ebef52c73c24f68f96312206a150f20ade067c56debe8fae8ea8` |

```bash
uv run hf download YukiKondoVision/FoVE-Former fove_former_simfoveds.pth --local-dir weights
sha256sum weights/fove_former_simfoveds.pth
```

The checkpoint is placed at `weights/fove_former_simfoveds.pth`; any other path can be passed with `--resume`.

## Troubleshooting

| Symptom | Fix |
|:--|:--|
| `ModuleNotFoundError: No module named 'DCNv3'` | DCNv3 is not built, or was removed by `uv sync`. Rebuild it as above. |
| `nvcc` not found while building DCNv3 | Install the CUDA toolkit and add its `bin/` to `PATH` (or set `CUDA_HOME`). |
| `no kernel image is available for execution on the device` | `TORCH_CUDA_ARCH_LIST` does not include your GPU. Rebuild DCNv3 with the right compute capability. |
| Weights & Biases asks for a login | Pass `--dont_log_wandb`, or install without `--extra wandb`. |

The experimental generative completion uses a separate environment; see [EXPERIMENTAL.md](EXPERIMENTAL.md#setup).
