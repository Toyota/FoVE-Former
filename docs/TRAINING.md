# Training

[← Back to README](../README.md)

FoVE-Former is trained on the SimFoVEDS *train* split in three stages (Sec. 5.5 and 6.1 of the paper). Each stage
starts from the checkpoint of the previous stage. Prepare the dataset ([DATASET.md](DATASET.md)) and the third-party
pretrained weights ([INSTALL.md](INSTALL.md#pretrained-weights)) first.

<p align="center">
  <img src="train_flow.png" alt="Three-stage training" width="85%">
</p>

| Stage | Config | Trains | Epochs (paper) |
|---|---|---|---|
| 1. Alignment | `configs/model/align/high_res_wo_align.yaml` | alignment decoder | 27 |
| 2. Blending | `configs/model/blending/high_res_w_blending.yaml` | blending decoder (Outpaint Fusion) | 7 |
| 3. Completion | `configs/model/completion/high_res_w_completion.yaml` | completion module | 32 |

The paper uses 8 GPUs with a batch size of 1 per GPU (total batch size 8), AdamW with a weight decay
of 0.01, and MultiStepLR (x0.1 every 28,125 iterations). The learning rates are defined in the config files.

## Running all stages

```bash
bash train_full.sh
```

## Running a single stage

```bash
# Stage 1
bash train_x8.sh --param_file configs/model/align/high_res_wo_align.yaml --condition_name 1st
# Stage 2 (resume from stage 1)
bash train_x8.sh --param_file configs/model/blending/high_res_w_blending.yaml --condition_name 2nd --resume result/1st
# Stage 3 (resume from stage 2)
bash train_x8.sh --param_file configs/model/completion/high_res_w_completion.yaml --condition_name 3rd --resume result/2nd
```

Set `NUM_GPUS` to change the number of GPUs. Weights & Biases logging is enabled when `wandb` is installed
(`uv sync --frozen --extra wandb`); pass `--dont_log_wandb` to disable it.

## Arguments of `train.py`

| Argument | Default | Description |
|---|---|---|
| `--param_file` | `./configs/model/default.yaml` | Model / stage configuration |
| `--dataset_config` | `./configs/dataset/simis_only_city_easy_efficient.yaml` | Dataset configuration |
| `--gpu_batch_size` | `4` | Batch size per GPU (the paper uses 1) |
| `--train_resolution` | `medium` | Resolution preset (`high` in the paper) |
| `--resume` | `None` | Checkpoint file or result directory to start from |
| `--condition_name` | `None` | Name of the result directory |
| `--use_timestamp` | `False` | Prefix the result directory with a timestamp |
| `--dont_log_wandb` | `False` | Disable Weights & Biases logging |
| `--wandb_entity` | `None` | Weights & Biases entity |
| `--only_test` | `False` | Skip training and run the test phase only |
| `--debug_mode` | `False` | Debug mode |

## Outputs

```text
result/<condition name>/
├── latest.pth          # latest checkpoint
├── iter_<N>.pth        # checkpoints saved every 25k iterations
└── image/              # training visualizations
```
