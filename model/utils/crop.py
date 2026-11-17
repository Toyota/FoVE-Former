# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch


def get_nonzero_coordinates_batch(images):
    """
    Get the minimum and maximum nonzero coordinates (x, y) in
    a batch of grayscale images.
    """
    min_coords_list = []
    max_coords_list = []
    for image in images:
        nonzero_indices = torch.nonzero(image)
        if len(nonzero_indices) == 0:
            min_coords, max_coords = None, None
        else:
            min_coords = torch.min(nonzero_indices, dim=0).values
            max_coords = torch.max(nonzero_indices, dim=0).values
        min_coords_list.append(min_coords[1:])
        max_coords_list.append(max_coords[1:])
    return min_coords_list, max_coords_list


def crop_image(image, min_coords, max_coords):
    """
    Crop an image based on the minimum and maximum nonzero coordinates (x, y).
    """
    if min_coords is None or max_coords is None:
        return image  # No nonzero coordinates found, return original image
    cropped_image = image[:, min_coords[0]:max_coords[0]+1, min_coords[1]:max_coords[1]+1]
    return cropped_image


def crop_image_batch(images, min_coords_list, max_coords_list):
    """
    Crop a batch of images based on the minimum and maximum nonzero coordinates (x, y).
    """
    cropped_images = []
    for image, min_coords, max_coords in zip(images, min_coords_list, max_coords_list):
        cropped_image = crop_image(image, min_coords, max_coords)
        cropped_images.append(cropped_image)
    return cropped_images


def crop_ref_mask(images, masks):
    min_coords_list, max_coords_list = get_nonzero_coordinates_batch(masks)
    cropped_images = []
    cropped_masks = []
    for image, mask, min_coords, max_coords in zip(images, masks, min_coords_list, max_coords_list):
        cropped_image = crop_image(image, min_coords, max_coords)
        cropped_images.append(cropped_image)
        cropped_mask = crop_image(mask, min_coords, max_coords)
        cropped_masks.append(cropped_mask)
    return cropped_images, cropped_masks, min_coords_list, max_coords_list


if __name__ == "__main__":
    B, H, W = 2, 4, 4
    images = torch.tensor([
        [[0, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 0, 1],
         [0, 0, 0, 0]],
        [[1, 0, 0, 0],
         [1, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        [[1, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 1, 0],
         [1, 0, 0, 0]]
    ], dtype=torch.float32).unsqueeze(1) * 0.5  # Adding channel dimension

    # Get nonzero min-max coordinates batch-wise
    batch_min_coords, batch_max_coords = get_nonzero_coordinates_batch(images)
    # Cooridinates example
    """
    Non-zero coordinates:
        tensor([[0, 1, 1],
                [0, 2, 3]])
        tensor([[0, 0, 0],
                [0, 1, 0]])
        tensor([[0, 0, 0],
                [0, 2, 2],
                [0, 3, 0]])

    Min, Max:
                               -> Batch (dim[h, w], dim[h, w], ..., dim[h, w])
        Batch min coordinates: [tensor([1, 1]), tensor([0, 0]), tensor([0, 0])]
        Batch max coordinates: [tensor([2, 3]), tensor([1, 0]), tensor([3, 2])]
    """

    print("Batch min coordinates:", batch_min_coords)
    print("Batch max coordinates:", batch_max_coords)

    # Crop images based on nonzero coordinates
    cropped_images = crop_image_batch(images, batch_min_coords, batch_max_coords)
    print("Original images shape:", images.shape)
    for img in cropped_images:
        print("Cropped images shape:", img.shape, "\n", img)
