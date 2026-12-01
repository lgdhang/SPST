"""Generate all test outputs and optionally measure standardized model runtime."""

import argparse
import json
from pathlib import Path

import torch
from torchvision.utils import save_image

from spst.checkpoint import load_checkpoint, read_config
from spst.data import PairDataset, load_manifest, set_seed
from spst.model import SPST, VARIANTS, denormalize


def measure_runtime(model, content, style, warmup, repeats):
    device = content.device
    with torch.no_grad():
        for _ in range(warmup):
            model(content, style)
        if device.type == "cuda":
            torch.cuda.synchronize()
        import time
        start = time.perf_counter()
        for _ in range(repeats):
            model(content, style)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return elapsed / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--data", default="configs/data_manifest.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--measure-runtime", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--timing-repeats", type=int, default=50)
    parser.add_argument("--allow-incomplete", action="store_true", help="Debugging only")
    args = parser.parse_args()

    config = read_config(args.config)
    set_seed(config["seed"], config["deterministic"])
    device = torch.device(args.device)
    manifest = load_manifest(args.data)
    if not args.allow_incomplete and len(manifest["test_pairs"]) != config["expected_test_pairs"]:
        raise ValueError("Evaluation must use the complete fixed test manifest")
    dataset = PairDataset(manifest["test_pairs"])
    model = SPST(args.variant).to(device)
    checkpoint = load_checkpoint(
        args.checkpoint, model, config, require_final=not args.allow_incomplete
    )
    model.eval()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for pair_id, content, style in dataset:
            content = content.unsqueeze(0).to(device)
            style = style.unsqueeze(0).to(device)
            generated = model(content, style)
            save_image(denormalize(generated), output_dir / f"{pair_id}.png")
            print(f"Generated {pair_id}", flush=True)

    if args.measure_runtime:
        _, content, style = dataset[0]
        content = content.unsqueeze(0).to(device)
        style = style.unsqueeze(0).to(device)
        seconds = measure_runtime(model, content, style, args.warmup, args.timing_repeats)
        runtime = {
            "variant": args.variant,
            "checkpoint_iteration": checkpoint["iteration"],
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch": torch.__version__,
            "image_size": 256,
            "batch_size": 1,
            "scope": "complete SPST forward pass on preloaded normalized tensors; excludes disk I/O",
            "warmup": args.warmup,
            "timing_repeats": args.timing_repeats,
            "seconds_per_image": seconds,
        }
        with (output_dir / "runtime.json").open("w", encoding="utf-8") as handle:
            json.dump(runtime, handle, indent=2)
        print(json.dumps(runtime, indent=2))


if __name__ == "__main__":
    main()
