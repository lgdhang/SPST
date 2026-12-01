"""Metrics shared by every method and all 100 fixed test pairs."""

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .losses import content_loss, dino_structural_loss, style_loss
from .model import denormalize, dino_resize


def _gaussian_kernel(device, dtype):
    radius = 5
    coordinates = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(coordinates**2) / (2 * 1.5**2))
    kernel = kernel / kernel.sum()
    return kernel[:, None] * kernel[None, :]


def ssim(first: Tensor, second: Tensor) -> Tensor:
    """Per-image SSIM using a standard 11x11 Gaussian window and valid filtering."""
    if first.shape != second.shape or first.ndim != 4 or first.shape[0] != 1:
        raise ValueError("SSIM expects two identically shaped [1,3,H,W] tensors")
    coefficients = first.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    first = (first * coefficients).sum(dim=1, keepdim=True)
    second = (second * coefficients).sum(dim=1, keepdim=True)
    window = _gaussian_kernel(first.device, first.dtype)[None, None]
    mu1 = F.conv2d(first, window)
    mu2 = F.conv2d(second, window)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
    sigma1_sq = F.conv2d(first * first, window) - mu1_sq
    sigma2_sq = F.conv2d(second * second, window) - mu2_sq
    sigma12 = F.conv2d(first * second, window) - mu1_mu2
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return score.mean()


def compute_metrics(model, content: Tensor, style: Tensor, generated: Tensor, lpips_model):
    with torch.no_grad():
        content_vgg = model.vgg(content, layers=("relu4_1",))
        style_vgg = model.vgg(
            style, layers=("relu1_1", "relu2_1", "relu3_1", "relu4_1")
        )
        generated_vgg = model.vgg(
            generated, layers=("relu1_1", "relu2_1", "relu3_1", "relu4_1")
        )
        content_tokens = model._dino_tokens(content)
        generated_tokens = model._dino_tokens(generated)
        content_rgb = denormalize(content)
        generated_rgb = denormalize(generated)
        values = {
            "content_loss": content_loss(generated_vgg, content_vgg).item(),
            "style_loss": style_loss(generated_vgg, style_vgg).item(),
            "structure_loss": dino_structural_loss(generated_tokens, content_tokens).item(),
            "ssim": ssim(content_rgb, generated_rgb).item(),
            "lpips": lpips_model(content_rgb * 2 - 1, generated_rgb * 2 - 1).mean().item(),
        }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"Non-finite metric detected: {values}")
    return values
