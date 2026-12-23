#!/bin/bash
# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

# Train one stage with 8 GPUs.
# Usage: bash train_x8.sh --param_file <stage config> --condition_name <name> [--resume <checkpoint>] [...]
set -euo pipefail
NUM_GPUS=${NUM_GPUS:-8}
port=$(python utils/find_available_port.py 29500 29510)
WORLD_SIZE=$NUM_GPUS torchrun --rdzv-endpoint=localhost:$port --nproc_per_node=$NUM_GPUS --nnodes=1 train.py \
  --gpu_batch_size 1 --train_resolution high \
  --dataset_config configs/dataset/simis_only_city_easy_efficient.yaml "$@"
