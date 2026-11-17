#!/bin/bash
# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.


# set the data config
dataset_config="./configs/dataset/simis_only_city_easy_efficient.yaml"

# set the model configs
model_config_1st="./configs/model/align/high_res_wo_align.yaml"
model_config_2nd="./configs/model/blending/high_res_w_blending.yaml"
model_config_3rd="./configs/model/completion/high_res_w_completion.yaml"

# condition_name
condition_name_1st="1st_final"
condition_name_2nd="2nd_final"
condition_name_3rd="3rd_final"

echo "======================================"
echo "3-Stage Training Pipeline"
echo "======================================"

# 1st training
echo ""
echo "======================================"
echo "Stage 1: Alignment Learning"
echo "======================================"
available_port=$(python utils/find_available_port.py 29500 29510)
echo "PORT=$available_port"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 WORLD_SIZE=8 torchrun \
--rdzv-endpoint=localhost:$available_port --nproc_per_node=8 --nnodes=1 \
train.py --gpu_batch_size 1 --train_resolution high \
--condition_name $condition_name_1st \
--param_file $model_config_1st \
--dataset_config $dataset_config

if [ ! -d "result/$condition_name_1st" ]; then
    echo "Error: Stage 1 failed or result directory not found"
    exit 1
fi

# 2nd training
echo ""
echo "======================================"
echo "Stage 2: Blending Learning"
echo "======================================"
available_port=$(python utils/find_available_port.py 29500 29510)
echo "PORT=$available_port"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 WORLD_SIZE=8 torchrun \
--rdzv-endpoint=localhost:$available_port --nproc_per_node=8 --nnodes=1 \
train.py --gpu_batch_size 1 --train_resolution high \
--condition_name $condition_name_2nd \
--param_file $model_config_2nd \
--dataset_config $dataset_config \
--resume result/$condition_name_1st

if [ ! -d "result/$condition_name_2nd" ]; then
    echo "Error: Stage 2 failed or result directory not found"
    exit 1
fi

# 3rd training
echo ""
echo "======================================"
echo "Stage 3: Completion Learning"
echo "======================================"
available_port=$(python utils/find_available_port.py 29500 29510)
echo "PORT=$available_port"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 WORLD_SIZE=8 torchrun \
--rdzv-endpoint=localhost:$available_port --nproc_per_node=8 --nnodes=1 \
train.py --gpu_batch_size 1 --train_resolution high \
--condition_name $condition_name_3rd \
--param_file $model_config_3rd \
--dataset_config $dataset_config \
--resume result/$condition_name_2nd

if [ ! -d "result/$condition_name_3rd" ]; then
    echo "Error: Stage 3 failed or result directory not found"
    exit 1
fi

echo ""
echo "======================================"
echo "3-Stage Training Completed!"
echo "======================================"
echo "Stage 1: result/$condition_name_1st"
echo "Stage 2: result/$condition_name_2nd"
echo "Stage 3: result/$condition_name_3rd"
echo "======================================"
