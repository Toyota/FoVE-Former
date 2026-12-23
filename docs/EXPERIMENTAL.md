# Experimental: Dense Re-warp and Generative Completion

[← Back to README](../README.md)

> [!WARNING]
> Optional post-processing that is **not part of the paper** and **not used for any reported number**. The default
> inference is unchanged and reproduces the paper.

The network and its predicted warp field are kept as they are. Only how the warped target is rendered and how the
expanded region is completed are replaced, both by `scripts/generative_fill.py`.

| Option | What it does | Deterministic |
|:--|:--|:--:|
| default | **Dense re-warp**: re-samples `I_trg` backwards through the predicted warp instead of forward splatting, which removes sampling gaps and the resulting blur. Runs on CPU. | ✅ |
| `--generative` | Dense re-warp, then the whole expanded region is regenerated with FLUX.2, guided by a VLM description of both input images. | ❌ |

## Usage

```bash
# 1. FoVE-Former inference with the warp export
WORLD_SIZE=1 uv run torchrun --nproc_per_node=1 --nnodes=1 eval.py \
  --gpu_batch_size 1 --train_resolution high --dont_log_wandb \
  --param_file configs/model/test/high_res_test.yaml \
  --resume weights/fove_former_simfoveds.pth \
  --condition_name demo --demo_file demo/pairs.txt --export-warp

# 2a. Dense re-warp (base environment)
uv run python scripts/generative_fill.py \
  --export-dir result_test/<run>/fove-former-export --pc-dir result_test/<run>/fove-former-gen/img \
  --out-dir out_dense

# 2b. Generative completion (separate environment, see Setup)
export OPENAI_API_KEY=...             # for the scene description; not needed with --no-vlm
.venv-gen/bin/python scripts/generative_fill.py --generative --seed 0 \
  --export-dir result_test/<run>/fove-former-export --pc-dir result_test/<run>/fove-former-gen/img \
  --out-dir out_gen
```

`--export-warp` only adds the `fove-former-export/` directory; the FP and PC outputs are bit-identical to a run without it.

## Setup

`--generative` uses FLUX.2, which needs a newer PyTorch than the base environment. Create a separate environment once:

```bash
uv venv --python 3.11 .venv-gen
uv pip install --python .venv-gen/bin/python -r requirements-generative.txt
```

Accept the FLUX [dev] Non-Commercial License on the [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev)
model page and log in to Hugging Face (`huggingface-cli login` or `HF_TOKEN`). The weights
[`diffusers/FLUX.2-dev-bnb-4bit`](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) and
[`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) are downloaded on the
first run.

## Pipeline

0. **Scene description.** A VLM (OpenAI `gpt-4o-mini`) describes the scene from `I_ref` and `I_trg`. Skip it with
   `--no-vlm`, or give your own description with `--scene-prompt-file`.
1. **Global generation.** FLUX.2 [dev] regenerates the whole expanded region at low resolution, conditioned on `I_ref`
   and the colour-matched `I_trg`, which keeps tone and structure consistent across the image.
2. **Detail refinement.** FLUX.2 [klein] refines full-resolution tiles, using the matching crop of `I_trg` as a detail
   reference.

`I_ref` and confidently re-warped pixels are kept as they are.

## Options

| Option | Description |
|:--|:--|
| `--generative` | Generative completion (shortcut for `--mode generative`) |
| `--mode both` | Write both the dense re-warp and the generative output |
| `--no-vlm` | Do not call the VLM; use a neutral prompt (nothing is sent to OpenAI) |
| `--scene-prompt-file` | Use your own scene description |
| `--seed` | Random seed of the diffusion models |
| `--ids` | Process only these pairs |
| `--stage1-model` / `--stage2-model` | Hugging Face ID or local path of the FLUX.2 weights |

Run `python scripts/generative_fill.py --help` for all options.

## Notes

- With the VLM step, down-scaled copies of the input images are sent to the OpenAI API.
- FLUX.2 [dev] is for non-commercial use only.
- Regions that neither input observes receive plausible but unverifiable content. Do not use the generative output for
  fidelity-oriented evaluation.

## Tests

```bash
python -m unittest tests.test_generative_completion     # CPU only
```
