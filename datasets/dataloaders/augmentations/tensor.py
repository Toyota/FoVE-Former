# Based on code by Toyota Research Institute (TRI-ML/vidar), used with permission.
# Modifications Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch
import torchvision.transforms as transforms
from datasets.utils.decorators import iterate1
from datasets.utils.types import is_dict


@iterate1
def to_tensor(matrix, tensor_type='torch.FloatTensor'):
    """Casts a matrix to a torch.Tensor"""
    return torch.Tensor(matrix).type(tensor_type)


@iterate1
@iterate1
def to_tensor_permute(matrix, tensor_type='torch.FloatTensor'):
    """Casts a matrix to a torch.Tensor"""
    return torch.Tensor(matrix).type(tensor_type).permute(2, 0, 1)


@iterate1
def to_tensor_image(image, tensor_type='torch.FloatTensor'):
    """Casts an image to a torch.Tensor"""
    transform = transforms.ToTensor()
    return transform(image).type(tensor_type)


def recursive_to_tensor(data, tensor_type='torch.FloatTensor', permute=False):
    if is_dict(data):
        for (key, value) in data.items():
            data[key] = recursive_to_tensor(value, tensor_type=tensor_type, permute=permute)
        return data
    else:
        if permute:
            return to_tensor_permute(data, tensor_type=tensor_type)
        else:
            return to_tensor(data, tensor_type=tensor_type)


@iterate1
def to_tensor_sample(sample, tensor_type='torch.FloatTensor'):
    """
    Casts the keys of sample to tensors.

    Parameters
    ----------
    sample : dict
        Input sample
    tensor_type : str
        Type of tensor we are casting to

    Returns
    -------
    sample : dict
        Sample with keys cast as tensors
    """
    # Convert using torchvision
    keys = ['rgb', 'mask', 'depth']
    for key_sample, val_sample in sample.items():
        for key in keys:
            if key in key_sample:
                sample[key_sample] = to_tensor_image(val_sample, tensor_type)
    # Convert from numpy
    keys = ['intrinsics', 'pose', 'optical_flow', 'valid_gt']
    keys_permute = ['optical_flow']
    for key_sample, val_sample in sample.items():
        for key in keys:
            if key in key_sample:
                sample[key_sample] = recursive_to_tensor(val_sample, tensor_type, permute=(key_sample in keys_permute))
    return sample
