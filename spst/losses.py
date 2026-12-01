"""Training and evaluation losses with one shared numerical definition."""

from typing import Dict, Optional

import torch
from torch import Tensor
import torch.nn.functional as F


STYLE_LAYERS = ("relu1_1", "relu2_1", "relu3_1", "relu4_1")


def channel_mean_std(features: Tensor):
    # unbiased=False keeps training and evaluation identical and handles 1x1 maps.
    mean = features.mean(dim=(2, 3))
    std = features.std(dim=(2, 3), unbiased=False)
    return mean, std


def instance_normalize(features: Tensor, eps: float = 1e-5) -> Tensor:
    mean, std = channel_mean_std(features)
    return (features - mean[:, :, None, None]) / (std[:, :, None, None] + eps)


def content_loss(generated_features: Dict[str, Tensor], content_features: Dict[str, Tensor]) -> Tensor:
    return F.mse_loss(
        instance_normalize(generated_features["relu4_1"]),
        instance_normalize(content_features["relu4_1"]),
    )


def style_loss(generated_features: Dict[str, Tensor], style_features: Dict[str, Tensor]) -> Tensor:
    # Eq. (17): sum, not average, over relu1_1 through relu4_1.
    losses = []
    for layer in STYLE_LAYERS:
        generated_mean, generated_std = channel_mean_std(generated_features[layer])
        style_mean, style_std = channel_mean_std(style_features[layer])
        losses.append(
            F.mse_loss(generated_mean, style_mean)
            + F.mse_loss(generated_std, style_std)
        )
    return torch.stack(losses).sum()


def dino_structural_loss(generated_tokens: Tensor, content_tokens: Tensor) -> Tensor:
    """Eq. (15): squared L2 norm per image, then mean over the batch.

    Both tensors contain N=256 patch tokens only. The DINO encoder's parameters
    are frozen, but generated_tokens must remain attached to the autograd graph.
    """
    if generated_tokens.shape != content_tokens.shape:
        raise ValueError("DINO content/generated token shapes must match")
    if generated_tokens.ndim != 3 or generated_tokens.shape[1:] != (256, 384):
        raise ValueError(f"Expected [B, 256, 384] patch tokens, got {tuple(generated_tokens.shape)}")
    return ((generated_tokens - content_tokens) ** 2).sum(dim=(1, 2)).mean()


def training_losses(
    model,
    generated: Tensor,
    content: Tensor,
    style: Tensor,
    content_features: Optional[Dict[str, Tensor]] = None,
    style_features: Optional[Dict[str, Tensor]] = None,
):
    generated_vgg, generated_dino = model.generated_features(generated)
    with torch.no_grad():
        if content_features is None:
            content_features = model.vgg(content, layers=("relu4_1",))
        if style_features is None:
            style_features = model.vgg(style, layers=("relu1_1", "relu2_1", "relu3_1", "relu4_1"))
        content_dino = model._dino_tokens(content) if model.lambda_d > 0 else None

    loss_c = content_loss(generated_vgg, content_features)
    loss_s = style_loss(generated_vgg, style_features)
    if model.lambda_d > 0:
        # Critically, generated_dino was computed with autograd enabled.
        loss_d = dino_structural_loss(generated_dino, content_dino)
    else:
        loss_d = generated.sum() * 0.0
    return loss_c, loss_s, loss_d
