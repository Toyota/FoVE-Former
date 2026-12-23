# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.
"""Structural similarity (SSIM) used as a training loss.

Implements the SSIM index of Wang et al., "Image Quality Assessment: From Error
Visibility to Structural Similarity", IEEE TIP 2004, with an isotropic Gaussian
window (sigma = 1.5) and zero padding, for images with values in [0, 1].
"""
import torch
import torch.nn.functional as F

_SIGMA = 1.5
_K1 = 0.01
_K2 = 0.03


def gaussian_window(size: int, sigma: float = _SIGMA, channels: int = 3) -> torch.Tensor:
    """Return a normalized 2-D Gaussian kernel of shape (channels, 1, size, size)."""
    coords = torch.arange(size, dtype=torch.float64) - size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2)).to(torch.float32)
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, size, size).contiguous()


class SSIMLoss(torch.nn.Module):
    """Mean SSIM between two image batches (higher is more similar).

    Args:
        window_size: Side length of the Gaussian window.
        size_average: If True, return a scalar averaged over the batch;
            otherwise return one value per image.
    """

    def __init__(self, window_size: int = 11, size_average: bool = True) -> None:
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 3
        self.register_buffer("window", gaussian_window(window_size, channels=self.channel), persistent=False)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        if img1.shape != img2.shape:
            raise ValueError(f"SSIMLoss: shape mismatch {tuple(img1.shape)} vs {tuple(img2.shape)}")
        if img1.dim() != 4 or img1.shape[1] != self.channel:
            raise ValueError(f"SSIMLoss: expected (N, {self.channel}, H, W), got {tuple(img1.shape)}")

        window = self.window.to(device=img1.device, dtype=img1.dtype)
        pad = self.window_size // 2

        def blur(x: torch.Tensor) -> torch.Tensor:
            return F.conv2d(x, window, padding=pad, groups=self.channel)

        mean_x, mean_y = blur(img1), blur(img2)
        var_x = blur(img1 * img1) - mean_x.pow(2)
        var_y = blur(img2 * img2) - mean_y.pow(2)
        cov_xy = blur(img1 * img2) - mean_x * mean_y

        c1, c2 = _K1 ** 2, _K2 ** 2
        # SSIM(x, y) = (2 mu_x mu_y + C1)(2 sigma_xy + C2) / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))
        numerator = (2 * (mean_x * mean_y) + c1) * (2 * cov_xy + c2)
        denominator = (mean_x.pow(2) + mean_y.pow(2) + c1) * (var_x + var_y + c2)
        ssim_map = numerator / denominator

        if self.size_average:
            return ssim_map.mean()
        return ssim_map.flatten(1).mean(dim=1)
