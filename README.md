<div align="center">

<h1>FoVE: Field-of-View Expansion</h1>

<h3>Beyond Image Stitching: A Novel Formulation of Image Stitching<br>Based on Geometric and Photometric Consistency</h3>

**Yuki Kondo**<sup>1</sup> · **Takayuki Kanai**<sup>1</sup> · **Kota Shinjo**<sup>1</sup> · **Ken Sakurada**<sup>2</sup>

<sup>1</sup>Frontier Research Center, Toyota Motor Corporation &nbsp;&nbsp; <sup>2</sup>Kyoto University

*Journal of Visual Communication and Image Representation (JVCIR), 2027*

<a href="https://doi.org/10.1016/j.jvcir.2026.105022"><img src="https://img.shields.io/badge/Paper-JVCIR%202027-1f6feb?logo=elsevier&logoColor=white" alt="Paper"></a> <a href="https://arxiv.org/abs/2612.03142"><img src="https://img.shields.io/badge/arXiv-2612.03142-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a> <a href="https://toyotafrc.github.io/FoVE-Proj/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white" alt="Project Page"></a> <a href="https://huggingface.co/datasets/YukiKondoVision/SimFoVEDS"><img src="https://img.shields.io/badge/Dataset-SimFoVEDS-f59e0b?logo=unrealengine&logoColor=white" alt="Dataset"></a> <a href="#-model-zoo"><img src="https://img.shields.io/badge/Weights-FoVE--Former-8b5cf6?logo=pytorch&logoColor=white" alt="Weights"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey" alt="License"></a>

[**Installation**](docs/INSTALL.md) &nbsp;|&nbsp; [**Dataset**](docs/DATASET.md) &nbsp;|&nbsp; [**Training**](docs/TRAINING.md) &nbsp;|&nbsp; [**Evaluation**](docs/EVALUATION.md) &nbsp;|&nbsp; [**Experimental**](docs/EXPERIMENTAL.md)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="FoVE-Former teaser" width="100%">
  <br>
  <em>Given a reference image <code>I_ref</code> and a target image <code>I_trg</code> (left), FoVE-Former expands the
  field of view of <code>I_ref</code> in two ways: <b>FP</b> (middle) keeps only geometrically valid observed pixels, and
  <b>PC</b> (right) also completes the sparse regions inside their convex hull.</em>
</p>

## 🔥 News

- **2026-12** — Pretrained weights ([🤗 FoVE-Former](https://huggingface.co/YukiKondoVision/FoVE-Former)) and the dataset ([🤗 SimFoVEDS](https://huggingface.co/datasets/YukiKondoVision/SimFoVEDS)) are released on Hugging Face.
- **2026-11** — Code for inference, evaluation and training is released.
- **2026-10** — FoVE is accepted to *Journal of Visual Communication and Image Representation*. 🎉

## ✨ Highlights

- 🧭 **A new formulation.** Image stitching is reformulated as *field-of-view expansion* (FoVE) of `I_ref` by `I_trg`,
  whose output must be **geometrically and photometrically consistent** with what the cameras actually observed.
- 📐 **Global, ground-truth-based evaluation.** GeoMask-PSNR and marginally cropped metrics evaluate the whole valid
  expanded region, not only the overlap.
- 🏙️ **SimFoVEDS.** A synthetic dataset rendered with Unreal Engine 5, with pixel-accurate ground truth for the
  expanded field of view (44K+ pairs).
- 🤖 **FoVE-Former.** A single model that produces both FP and PC outputs and generalizes **zero-shot** to real images.

## 🧭 Overview

<p align="center">
  <img src="assets/concept.png" alt="FoVE concept" width="100%">
  <br>
  <em>FoVE builds geometric and photometric consistency into the task and evaluates the whole valid region of the
  expanded image, which drives model improvement toward robust real-world performance.</em>
</p>

<p align="center">
  <img src="assets/overview.png" alt="FoVE-Former architecture" width="100%">
  <br>
  <em>FoVE-Former: a shared encoder with parallel alignment and blending decoders, a forward warp, Outpaint Fusion
  for photometric correction, and a completion module.</em>
</p>

## 📦 Model Zoo

| Model | Training data | Outputs | Download |
|:--|:--|:--:|:--:|
| FoVE-Former | SimFoVEDS (train) | FP + PC | [🤗 Hugging Face](https://huggingface.co/YukiKondoVision/FoVE-Former) |

Place the checkpoint at `weights/fove_former_simfoveds.pth`. SHA-256 and other options are listed in
[INSTALL.md](docs/INSTALL.md#pretrained-weights).

## 🛠️ Installation

```bash
git clone https://github.com/Toyota/FoVE-Former.git && cd FoVE-Former
uv sync --frozen
TORCH_CUDA_ARCH_LIST="8.6;9.0" uv pip install --no-build-isolation ./model/module/dcnv3/ops_dcnv3
uv run python scripts/download_pretrained.py
uv run hf download YukiKondoVision/FoVE-Former fove_former_simfoveds.pth --local-dir weights
```

See [docs/INSTALL.md](docs/INSTALL.md) for details and troubleshooting.

## 🚀 Quick Start

Write your image pairs to a text file, one pair per line (`<reference image> <target image>`), and run:

```bash
WORLD_SIZE=1 uv run torchrun --nproc_per_node=1 --nnodes=1 eval.py \
  --gpu_batch_size 1 --train_resolution high --dont_log_wandb \
  --param_file configs/model/test/high_res_test.yaml \
  --resume weights/fove_former_simfoveds.pth \
  --condition_name demo --demo_file demo/pairs.txt
```

Results are saved to `result_test/<timestamp>_demo_demo/` on a 7424x4176 canvas with `I_ref` at its center:

| Directory | Content |
|:--|:--|
| `fove-former-geo/img/` | FP output |
| `fove-former-gen/img/` | PC output |
| `fove-former-geo/certainty/` | Predicted visibility map |

## 📚 Documentation

| Document | Contents |
|:--|:--|
| 🛠️ [Installation](docs/INSTALL.md) | Environment, CUDA operator, pretrained weights, troubleshooting |
| 🏙️ [Dataset](docs/DATASET.md) | SimFoVEDS download, directory layout, splits |
| 🏋️ [Training](docs/TRAINING.md) | Three-stage training, arguments, outputs |
| 📊 [Evaluation](docs/EVALUATION.md) | Test-split inference, region-aware metrics, region-wise PSNR, reproducing the paper tables |
| 🧪 [Experimental](docs/EXPERIMENTAL.md) | Dense re-warp and generative completion (`--generative`), not used in the paper |

## 📈 Results

Quantitative comparison on the SimFoVEDS test split (Tables 3 and 4 of the paper). **Bold**: best.

<table>
<tr><th rowspan="2">Method</th><th colspan="3">FP task</th><th colspan="3">PC task</th></tr>
<tr><th>GeoMask-PSNR ↑</th><th>cSSIM@0.2 ↑</th><th>cLPIPS@0.2 ↓</th><th>GeoMask-PSNR ↑</th><th>cSSIM@0.2 ↑</th><th>cLPIPS@0.2 ↓</th></tr>
<tr><td>APAP</td><td align="center">18.98</td><td align="center">0.6551</td><td align="center">0.3078</td><td align="center">18.14</td><td align="center">0.6624</td><td align="center">0.3047</td></tr>
<tr><td>VFISNet</td><td align="center">20.24</td><td align="center">0.6539</td><td align="center">0.4667</td><td align="center">19.12</td><td align="center">0.6583</td><td align="center">0.4718</td></tr>
<tr><td>UDIS</td><td align="center">16.42</td><td align="center">0.6821</td><td align="center">0.3695</td><td align="center">15.55</td><td align="center">0.6648</td><td align="center">0.3831</td></tr>
<tr><td>UDIS2</td><td align="center">19.25</td><td align="center">0.7115</td><td align="center">0.3181</td><td align="center">18.32</td><td align="center">0.7183</td><td align="center">0.3166</td></tr>
<tr><td>DSFN</td><td align="center">21.02</td><td align="center">0.7288</td><td align="center">0.3313</td><td align="center">19.93</td><td align="center">0.7436</td><td align="center">0.3248</td></tr>
<tr><td><b>FoVE-Former (FP)</b></td><td align="center">29.21</td><td align="center"><b>0.9090</b></td><td align="center"><b>0.0956</b></td><td align="center">25.34</td><td align="center">0.9145</td><td align="center">0.1031</td></tr>
<tr><td><b>FoVE-Former (PC)</b></td><td align="center"><b>31.92</b></td><td align="center">0.9022</td><td align="center">0.1118</td><td align="center"><b>28.11</b></td><td align="center"><b>0.9361</b></td><td align="center"><b>0.0915</b></td></tr>
</table>

cPSNR, region-wise PSNR and how to reproduce these numbers are in [docs/EVALUATION.md](docs/EVALUATION.md).

## ✅ TODO

- [x] Inference, evaluation and training code
- [x] Experimental dense re-warp and generative completion
- [x] Pretrained FoVE-Former weights
- [x] SimFoVEDS dataset

## 📜 License

This repository, the pretrained FoVE-Former weights and the SimFoVEDS dataset are released under the
[CC BY-NC 4.0](LICENSE) license for **non-commercial use**. Third-party components keep their own licenses; see
[NOTICE](NOTICE).

<details>
<summary><b>Third-party components</b></summary>

| Component | License | Location |
|:--|:--|:--|
| Dataset loader (Toyota Research Institute, incl. [TRI-ML/vidar](https://github.com/TRI-ML/vidar)) | CC BY-NC 4.0 (used with permission) | `datasets/` |
| [RoMa](https://github.com/Parskatt/RoMa) | MIT | `model/roma/` |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Apache-2.0 | `model/roma/roma/models/transformer/` |
| [DCNv3 (InternImage)](https://github.com/OpenGVLab/InternImage) | MIT | `model/module/dcnv3/` |
| [Restormer](https://github.com/swz30/Restormer) | MIT | `model/module/restormer/` |
| [Softsplat](https://github.com/sniklaus/softmax-splatting) | Adobe Research License (non-commercial research only) | `model/module/softsplat/` |
| [diffusers](https://github.com/huggingface/diffusers), [transformers](https://github.com/huggingface/transformers), [accelerate](https://github.com/huggingface/accelerate), [SentencePiece](https://github.com/google/sentencepiece), [openai](https://github.com/openai/openai-python) (experimental) | Apache-2.0 | not vendored; `requirements-generative.txt` |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) (experimental) | MIT | not vendored; `requirements-generative.txt` |
| [protobuf](https://github.com/protocolbuffers/protobuf) (experimental) | BSD-3-Clause | not vendored; `requirements-generative.txt` |
| NVIDIA CUDA runtime wheels pulled in by PyTorch (experimental) | NVIDIA proprietary license | not vendored; `requirements-generative.txt` |
| [FLUX.2 \[dev\]](https://huggingface.co/black-forest-labs/FLUX.2-dev) weights (experimental) | FLUX \[dev\] Non-Commercial License | not included; downloaded by the user |
| [FLUX.2 \[klein\] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) weights (experimental) | Apache-2.0 | not included; downloaded by the user |
| [OpenAI API](https://platform.openai.com/) (experimental, optional) | OpenAI terms of use | external service |

The pretrained weights downloaded by `scripts/download_pretrained.py` are provided by their original authors under their
own licenses (DINOv2: Apache-2.0, RoMa: MIT).

</details>

## 🙏 Acknowledgements

This work builds on [RoMa](https://github.com/Parskatt/RoMa), [DINOv2](https://github.com/facebookresearch/dinov2),
[InternImage (DCNv3)](https://github.com/OpenGVLab/InternImage), [Restormer](https://github.com/swz30/Restormer),
[Softmax Splatting](https://github.com/sniklaus/softmax-splatting) and [vidar](https://github.com/TRI-ML/vidar).
We thank the authors for releasing their code.

## 📖 Citation

If you find FoVE useful in your research, please consider citing:

```bibtex
@article{kondo2026fove,
  title   = {Beyond Image Stitching: A Novel Formulation of Image Stitching Based on Geometric and Photometric Consistency},
  author  = {Kondo, Yuki and Kanai, Takayuki and Shinjo, Kota and Sakurada, Ken},
  journal = {Journal of Visual Communication and Image Representation},
  volume  = {122},
  pages   = {105022},
  year    = {2027},
  doi     = {10.1016/j.jvcir.2026.105022}
}
```
