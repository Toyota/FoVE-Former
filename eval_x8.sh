#!/bin/bash
# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

# Inference on the SimFoVEDS test split with 8 GPUs.
# Usage: bash eval_x8.sh [checkpoint] [extra eval.py arguments...]
set -euo pipefail
CKPT=${1:-weights/fove_former_simfoveds.pth}
shift || true
NUM_GPUS=${NUM_GPUS:-8}
port=$(python utils/find_available_port.py 29500 29510)
WORLD_SIZE=$NUM_GPUS torchrun --rdzv-endpoint=localhost:$port --nproc_per_node=$NUM_GPUS --nnodes=1 eval.py \
  --gpu_batch_size 1 --train_resolution high --dont_log_wandb \
  --param_file configs/model/test/high_res_test.yaml \
  --dataset_config configs/dataset/simis_only_city_easy_efficient_test.yaml \
  --resume "$CKPT" --condition_name test "$@"
