# Based on code by Toyota Research Institute (TRI-ML/vidar), used with permission.
# Modifications Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

from datasets.dataloaders.augmentations.tensor import to_tensor_sample
from datasets.utils.data import make_list


def no_transform(sample):
    sample = make_list(sample)
    sample = to_tensor_sample(sample)
    return sample[0]
