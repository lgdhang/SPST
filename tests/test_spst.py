"""Lightweight regression tests for the six repository concerns (a)-(f)."""

import inspect
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from spst.losses import (
    content_loss,
    dino_structural_loss,
    style_loss,
    training_losses,
)
from spst.metrics import ssim
from spst.model import (
    DinoGuidedStyleAttention,
    SPST,
    VARIANTS,
    VGGSymmetricDecoder,
    adain,
)


class FakeVGG(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 512, kernel_size=1, bias=False)
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, images, layers):
        base = self.projection(images)
        sizes = {"relu1_1": 256, "relu2_1": 128, "relu3_1": 64, "relu4_1": 32}
        return {
            layer: F.interpolate(base, size=(sizes[layer], sizes[layer]), mode="bilinear", align_corners=False)
            for layer in layers
        }


class FakeDINO(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 384, kernel_size=1, bias=False)
        self.calls = 0
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, images):
        self.calls += 1
        features = self.projection(images)
        features = F.interpolate(features, size=(16, 16), mode="bilinear", align_corners=False)
        return features.flatten(2).transpose(1, 2)


class ZeroLPIPS(nn.Module):
    def forward(self, first, second):
        return (first - second).sum() * 0


class ArchitectureTests(unittest.TestCase):
    def test_variant_definitions(self):
        self.assertEqual(VARIANTS["A"], {"use_dgsa": False, "lambda_d": 0.0})
        self.assertEqual(VARIANTS["B"], {"use_dgsa": True, "lambda_d": 0.0})
        self.assertEqual(VARIANTS["D"], {"use_dgsa": False, "lambda_d": 0.1})
        self.assertEqual(VARIANTS["C"], {"use_dgsa": True, "lambda_d": 0.1})

    def test_single_head_256_dimensional_attention(self):
        dgsa = DinoGuidedStyleAttention()
        aligned, attention = dgsa(torch.randn(2, 256, 384), torch.randn(2, 256, 384))
        self.assertEqual(dgsa.num_heads, 1)
        self.assertEqual(dgsa.query.out_features, 256)
        self.assertEqual(dgsa.key.out_features, 256)
        self.assertEqual(dgsa.value.out_features, 256)
        self.assertEqual(aligned.shape, (2, 256, 256))
        self.assertEqual(attention.shape, (2, 256, 256))
        self.assertTrue(torch.allclose(attention.sum(dim=-1), torch.ones(2, 256), atol=1e-6))

    def test_decoder_has_no_skip_input(self):
        self.assertEqual(list(inspect.signature(VGGSymmetricDecoder.forward).parameters), ["self", "features"])

    def test_baseline_is_vgg_adain(self):
        content = torch.randn(2, 4, 3, 3) * 2 + 1
        style = torch.randn(2, 4, 3, 3) * 3 - 2
        output = adain(content, style, eps=0)
        self.assertTrue(torch.allclose(output.mean((2, 3)), style.mean((2, 3)), atol=1e-5))
        self.assertTrue(torch.allclose(output.std((2, 3), unbiased=False), style.std((2, 3), unbiased=False), atol=1e-5))

    def test_frozen_dino_stays_in_eval_mode(self):
        model = SPST("C", vgg_encoder=FakeVGG(), dino_encoder=FakeDINO())
        model.train()
        self.assertFalse(model.dino.training)
        self.assertTrue(model.decoder.training)


class GradientTests(unittest.TestCase):
    def test_structure_loss_has_gradient(self):
        generated = torch.randn(2, 256, 384, requires_grad=True)
        content = torch.randn(2, 256, 384)
        loss = dino_structural_loss(generated, content)
        loss.backward()
        self.assertIsNotNone(generated.grad)
        self.assertGreater(generated.grad.abs().sum().item(), 0)

    def test_structure_loss_reaches_decoder_and_dgsa(self):
        torch.manual_seed(42)
        model = SPST("C", vgg_encoder=FakeVGG(), dino_encoder=FakeDINO())
        content = torch.randn(1, 3, 256, 256)
        style = torch.randn(1, 3, 256, 256)
        generated = model(content, style)
        loss_c, loss_s, loss_d = training_losses(model, generated, content, style)
        self.assertTrue(loss_d.requires_grad)
        loss_d.backward()
        decoder_gradient = model.decoder.network[1].weight.grad
        query_gradient = model.dgsa.query.weight.grad
        self.assertIsNotNone(decoder_gradient)
        self.assertIsNotNone(query_gradient)
        self.assertGreater(decoder_gradient.abs().sum().item(), 0)
        self.assertGreater(query_gradient.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(loss_c))
        self.assertTrue(torch.isfinite(loss_s))

    def test_without_structure_loss_skips_generated_dino(self):
        model = SPST("B", vgg_encoder=FakeVGG(), dino_encoder=FakeDINO())
        generated = model(torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256))
        calls_before = model.dino.calls
        model.generated_features(generated)
        self.assertEqual(model.dino.calls, calls_before)


class MetricTests(unittest.TestCase):
    def test_identical_images_have_unit_ssim(self):
        image = torch.rand(1, 3, 32, 32)
        self.assertAlmostEqual(ssim(image, image).item(), 1.0, places=5)

    def test_training_and_metric_losses_use_same_definitions(self):
        features_g = {name: torch.randn(1, 8, 8, 8) for name in ("relu1_1", "relu2_1", "relu3_1", "relu4_1")}
        features_c = {"relu4_1": torch.randn(1, 8, 8, 8)}
        features_s = {name: torch.randn(1, 8, 8, 8) for name in ("relu1_1", "relu2_1", "relu3_1", "relu4_1")}
        self.assertTrue(torch.isfinite(content_loss(features_g, features_c)))
        self.assertTrue(torch.isfinite(style_loss(features_g, features_s)))


if __name__ == "__main__":
    unittest.main()
