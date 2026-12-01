"""SPST architecture shared by training, inference, and ablation studies.

The learnable architecture follows Sections III-B and III-C of the manuscript:
single-head 256-dimensional DGSA, 1x1 token projection, concatenation-based
fusion without a residual shortcut, and a decoder without skip connections.
"""

from math import isqrt
from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torchvision.models import VGG19_Weights, vgg19


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VGG_LAYERS = ("relu1_1", "relu2_1", "relu3_1", "relu4_1")
LAYER_INDICES = {
    "relu1_1": 1,
    "relu2_1": 6,
    "relu3_1": 11,
    "relu4_1": 20,
    "relu5_1": 29,
}
VARIANTS = {
    "A": {"use_dgsa": False, "lambda_d": 0.0},
    "B": {"use_dgsa": True, "lambda_d": 0.0},
    "D": {"use_dgsa": False, "lambda_d": 0.1},
    "C": {"use_dgsa": True, "lambda_d": 0.1},
}


def denormalize(images: Tensor) -> Tensor:
    mean = images.new_tensor(IMAGENET_MEAN)[None, :, None, None]
    std = images.new_tensor(IMAGENET_STD)[None, :, None, None]
    return (images * std + mean).clamp(0.0, 1.0)


def normalize(images: Tensor) -> Tensor:
    mean = images.new_tensor(IMAGENET_MEAN)[None, :, None, None]
    std = images.new_tensor(IMAGENET_STD)[None, :, None, None]
    return (images - mean) / std


def dino_resize(images: Tensor) -> Tensor:
    """DINO receives 224x224 inputs even though VGG/decoder use 256x256."""
    return F.interpolate(images, size=(224, 224), mode="bicubic", align_corners=False)


class VGG19Encoder(nn.Module):
    """Frozen torchvision VGG-19 feature extractor using explicit layer indices."""

    def __init__(self, weights: Optional[VGG19_Weights] = VGG19_Weights.IMAGENET1K_V1):
        super().__init__()
        self.features = vgg19(weights=weights).features
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, images: Tensor, layers=VGG_LAYERS) -> Dict[str, Tensor]:
        unknown = set(layers) - set(LAYER_INDICES)
        if unknown:
            raise ValueError(f"Unknown VGG layers: {sorted(unknown)}")
        last = max(LAYER_INDICES[layer] for layer in layers)
        wanted = {LAYER_INDICES[layer]: layer for layer in layers}
        output = {}
        x = images
        for index, layer in enumerate(self.features[: last + 1]):
            x = layer(x)
            if index in wanted:
                output[wanted[index]] = x
        return output


class DINOv2Encoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 final-block patch tokens; CLS is never returned."""

    def __init__(self):
        super().__init__()
        self.backbone = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=True
        )
        self.backbone.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, images: Tensor) -> Tensor:
        tokens = self.backbone.forward_features(images)["x_norm_patchtokens"]
        if tokens.ndim != 3 or tokens.shape[-1] != 384:
            raise RuntimeError(f"Unexpected DINO token shape: {tuple(tokens.shape)}")
        return tokens


class DinoGuidedStyleAttention(nn.Module):
    """Single-head scaled dot-product attention with D=384 and d_k=256."""

    def __init__(self, dino_dim: int = 384, projection_dim: int = 256):
        super().__init__()
        self.num_heads = 1
        self.dino_dim = dino_dim
        self.projection_dim = projection_dim
        self.query = nn.Linear(dino_dim, projection_dim)
        self.key = nn.Linear(dino_dim, projection_dim)
        self.value = nn.Linear(dino_dim, projection_dim)

    def forward(self, content_tokens: Tensor, style_tokens: Tensor):
        if content_tokens.shape[-1] != self.dino_dim or style_tokens.shape[-1] != self.dino_dim:
            raise ValueError("DGSA expects 384-dimensional DINOv2 tokens")
        q = self.query(content_tokens)
        k = self.key(style_tokens)
        v = self.value(style_tokens)
        attention = torch.softmax(q @ k.transpose(1, 2) / (self.projection_dim**0.5), dim=-1)
        aligned = attention @ v
        return aligned, attention


def adain(content_features: Tensor, style_features: Tensor, eps: float = 1e-5) -> Tensor:
    """The actual VGG+AdaIN operation used by variants A and D."""
    content_mean = content_features.mean(dim=(2, 3), keepdim=True)
    content_std = content_features.std(dim=(2, 3), keepdim=True, unbiased=False)
    style_mean = style_features.mean(dim=(2, 3), keepdim=True)
    style_std = style_features.std(dim=(2, 3), keepdim=True, unbiased=False)
    normalized = (content_features - content_mean) / (content_std + eps)
    return normalized * (style_std + eps) + style_mean


class VGGSymmetricDecoder(nn.Module):
    """512-256-128-64-3 decoder, nearest upsampling, no skip connections."""

    def __init__(self):
        super().__init__()

        def conv(in_channels: int, out_channels: int, activate: bool = True):
            layers = [
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_channels, out_channels, kernel_size=3),
            ]
            if activate:
                layers.append(nn.ReLU(inplace=True))
            return layers

        self.network = nn.Sequential(
            *conv(512, 256),
            nn.Upsample(scale_factor=2, mode="nearest"),
            *conv(256, 256),
            *conv(256, 256),
            *conv(256, 256),
            *conv(256, 128),
            nn.Upsample(scale_factor=2, mode="nearest"),
            *conv(128, 128),
            *conv(128, 64),
            nn.Upsample(scale_factor=2, mode="nearest"),
            *conv(64, 64),
            *conv(64, 3, activate=False),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features)


class SPST(nn.Module):
    """One implementation for all Table 3 variants.

    A: VGG+AdaIN, no DINO loss. B: DGSA, no DINO loss.
    D: VGG+AdaIN + DINO loss. C: DGSA + DINO loss.
    """

    def __init__(
        self,
        variant: str = "C",
        vgg_encoder: Optional[nn.Module] = None,
        dino_encoder: Optional[nn.Module] = None,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Variant must be one of {tuple(VARIANTS)}, got {variant}")
        self.variant = variant
        self.use_dgsa = VARIANTS[variant]["use_dgsa"]
        self.lambda_d = VARIANTS[variant]["lambda_d"]
        self.vgg = vgg_encoder if vgg_encoder is not None else VGG19Encoder()
        self.requires_dino = self.use_dgsa or self.lambda_d > 0
        self.dino = dino_encoder
        if self.requires_dino and self.dino is None:
            self.dino = DINOv2Encoder()
        if self.dino is not None:
            self.dino.eval()
            for parameter in self.dino.parameters():
                parameter.requires_grad_(False)
        if self.use_dgsa:
            self.dgsa = DinoGuidedStyleAttention(dino_dim=384, projection_dim=256)
            self.token_projection = nn.Conv2d(256, 512, kernel_size=1)
            self.fusion = nn.Sequential(
                nn.Conv2d(1024, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
        self.decoder = VGGSymmetricDecoder()
        self.train()

    def train(self, mode: bool = True):
        # Keep frozen encoders in evaluation mode even while decoder/DGSA train.
        super().train(mode)
        self.vgg.eval()
        if self.dino is not None:
            self.dino.eval()
        return self

    def _dino_tokens(self, images: Tensor) -> Tensor:
        if self.dino is None:
            raise RuntimeError(f"Variant {self.variant} does not have a DINO encoder")
        return self.dino(dino_resize(images))

    def forward(self, content: Tensor, style: Tensor, return_attention: bool = False):
        # Input encoders are frozen; no gradient is needed into content/style images.
        with torch.no_grad():
            content_features = self.vgg(content, layers=("relu4_1",))
            content_vgg = content_features["relu4_1"]
            if self.use_dgsa:
                content_tokens = self._dino_tokens(content)
                style_tokens = self._dino_tokens(style)
            else:
                style_vgg = self.vgg(style, layers=("relu4_1",))["relu4_1"]

        attention = None
        if self.use_dgsa:
            aligned, attention = self.dgsa(content_tokens, style_tokens)
            batch, tokens, channels = aligned.shape
            grid = isqrt(tokens)
            if grid * grid != tokens:
                raise ValueError(f"Expected a square patch-token grid, got N={tokens}")
            aligned_map = aligned.transpose(1, 2).reshape(batch, channels, grid, grid)
            upsampled = F.interpolate(
                aligned_map,
                size=content_vgg.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            projected = self.token_projection(upsampled)
            # Eq. (8): concatenation followed by a fusion block; no residual shortcut.
            fused = self.fusion(torch.cat((content_vgg, projected), dim=1))
        else:
            # A and D are true VGG+AdaIN baselines, not raw DINO style-token injection.
            fused = adain(content_vgg, style_vgg)

        generated = self.decoder(fused)
        if return_attention:
            return generated, attention
        return generated

    def generated_features(self, generated: Tensor):
        # No no_grad here: gradients must reach the decoder/DGSA through frozen encoders.
        vgg_features = self.vgg(generated, layers=VGG_LAYERS)
        dino_tokens = self._dino_tokens(generated) if self.lambda_d > 0 else None
        return vgg_features, dino_tokens

    def learnable_parameters(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def learnable_state_dict(self):
        state = {"decoder": self.decoder.state_dict()}
        if self.use_dgsa:
            state.update(
                dgsa=self.dgsa.state_dict(),
                token_projection=self.token_projection.state_dict(),
                fusion=self.fusion.state_dict(),
            )
        return state

    def load_learnable_state_dict(self, state):
        self.decoder.load_state_dict(state["decoder"])
        if self.use_dgsa:
            self.dgsa.load_state_dict(state["dgsa"])
            self.token_projection.load_state_dict(state["token_projection"])
            self.fusion.load_state_dict(state["fusion"])
