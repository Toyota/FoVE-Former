# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import os
import torch
import numpy as np
from torchvision.transforms import ToPILImage
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial._qhull import QhullError
import cv2


def save_image_array(save_dir, images, gts=[], inputs=[], fnames=[]):
    _save_dir = save_dir
    os.makedirs(_save_dir, exist_ok=True)

    for b in range(images.size(0)):
        image_tensor_b = images[b]
        if len(gts) != 0:
            gt_b = gts[b]

        # Convert tensor to image
        image = ToPILImage()(image_tensor_b.cpu().detach().clamp_(0, 1))
        width, height = image.size
        image = image.resize((width // 2, height // 2))
        if len(gts) != 0:
            gt = ToPILImage()(gt_b.cpu().detach().clamp_(0, 1)).resize((width // 2, height // 2))

        if len(inputs) == 0:
            result = Image.new("RGB", (width // 2, height))
            result.paste(image, (0, 0))
            if len(gts) != 0:
                result.paste(gt, (0, height))
        else:
            result = Image.new("RGB", (width, height))
            img_ref = ToPILImage()(inputs[0][b].cpu().detach().clamp_(0, 1)).resize((width // 2, height // 2))
            img_trg = ToPILImage()(inputs[1][b].cpu().detach().clamp_(0, 1)).resize((width // 2, height // 2))
            result.paste(img_ref, (0, 0))
            result.paste(img_trg, (0, height // 2))
            result.paste(image, (width // 2, 0))
            if len(gts) != 0:
                result.paste(gt, (width // 2, height // 2))

        # Save image as JPEG
        path = os.path.join(_save_dir, f'{fnames[b].replace(".jpg", "")}_array.png')
        result.save(path)


def save_image(save_dir, images, fnames="output"):

    os.makedirs(save_dir, exist_ok=True)

    for b in range(images.size(0)):
        # Get tensor for each batch
        image_tensor_b = images[b]

        # Convert tensor to image
        image = ToPILImage()(image_tensor_b.cpu().detach().clamp_(0, 1))
        width, height = image.size

        # Save image as PNG
        path = os.path.join(save_dir, fnames[b].replace(".jpg", ".png"))
        image.save(path)


def fname_unique(fnames, save_dir):
    _fnames = []
    for fname in fnames:
        path = os.path.join(save_dir, fname.replace(".jpg", ".png"))
        if os.path.exists(path):
            _fnames.append(fname.replace(".png", "_1.png"))
        else:
            _fnames.append(fname)
    return _fnames


def get_convex_mask(mask: torch.Tensor, color=1.0) -> torch.Tensor:
    """

    Parameters
    ----------
    pts_lst: List[Tensor(?,2)] of valid pixels for masking out
    h: image h
    w: image w
    debug: Decide whether calls

    Returns Tensor of masked (=Convex Full) area ration inside the image, shaping [b,]
    -------

    """
    def is_tensor(data):
        """Checks if data is a torch tensor."""
        return isinstance(data, torch.Tensor)

    type_is_tensor = is_tensor(mask)
    if type_is_tensor:
        dtype = mask.dtype
        device = mask.device
        mask = mask.squeeze().to('cpu').detach().numpy().copy().astype(np.float32)  # ndarray(H,W)
    else:
        mask = mask.copy().astype(np.float32)  # ndarray(H,W)

    points = np.argwhere(mask == 1.0)

    try:
        hull = ConvexHull(points)
        convex_points = points[hull.vertices, ::-1]
        convex_mask = cv2.fillPoly(mask.copy(), [convex_points], color)
    except QhullError:
        convex_mask = mask
    if type_is_tensor:
        convex_mask = torch.from_numpy(convex_mask).to(dtype=dtype, device=device)
    return convex_mask
