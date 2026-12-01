"""Evaluate all five manuscript metrics on the complete fixed test manifest."""

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from spst.checkpoint import read_config
from spst.data import PairDataset, load_manifest
from spst.metrics import compute_metrics
from spst.model import SPST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--data", default="configs/data_manifest.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = read_config(args.config)
    device = torch.device(args.device)
    manifest = load_manifest(args.data)
    pairs = manifest["test_pairs"]
    if len(pairs) != config["expected_test_pairs"]:
        raise ValueError("The complete 100-pair test set is required; no silent subset evaluation")
    dataset = PairDataset(pairs)
    results_dir = Path(args.results_dir)
    missing = [pair["pair_id"] for pair in pairs if not (results_dir / f"{pair['pair_id']}.png").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} result images; first missing pair: {missing[0]}")

    # Only frozen metric encoders are needed; no trained checkpoint is loaded here.
    metric_model = SPST("C").to(device).eval()
    lpips_model = lpips.LPIPS(net=config["lpips_backbone"], verbose=False).to(device).eval()
    rows = []
    for pair_id, content, style in dataset:
        result_path = results_dir / f"{pair_id}.png"
        transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        with Image.open(result_path) as image:
            generated = transform(image.convert("RGB")).unsqueeze(0).to(device)
        values = compute_metrics(
            metric_model,
            content.unsqueeze(0).to(device),
            style.unsqueeze(0).to(device),
            generated,
            lpips_model,
        )
        rows.append({"pair_id": pair_id, **values})
        print(f"{args.method} {pair_id}: {values}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{args.method}_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metric_names = ["content_loss", "style_loss", "structure_loss", "ssim", "lpips"]
    summary = {
        "method": args.method,
        "num_pairs": len(rows),
        "metrics": {
            name: {
                "mean": float(np.mean([row[name] for row in rows])),
                "sample_std": float(np.std([row[name] for row in rows], ddof=1)),
            }
            for name in metric_names
        },
        "protocol": {
            "input_resolution": 256,
            "dino_resolution": 224,
            "dino_tokens": "256 patch tokens only; CLS excluded",
            "content": "MSE of instance-normalized relu4_1 features",
            "style": "sum of channel mean/std MSE over relu1_1 through relu4_1",
            "structure": "per-image squared L2 over patch tokens, averaged over test pairs",
            "ssim": config["ssim_protocol"],
            "lpips": config["lpips_backbone"],
        },
        "versions": {
            "torch": torch.__version__,
            "lpips": importlib.metadata.version("lpips"),
        },
    }
    with (output_dir / f"{args.method}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
