"""Train one manuscript ablation variant using a dataset, never a single pair."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from spst.checkpoint import load_checkpoint, read_config, save_checkpoint
from spst.data import PairedTrainingDataset, load_manifest, set_seed
from spst.losses import training_losses
from spst.model import SPST, VARIANTS


def seed_worker(worker_id):
    # Pairing/augmentation has independent deterministic seeds; this covers libraries too.
    del worker_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--data", default="configs/data_manifest.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--iterations", type=int, help="Debugging override; not valid for paper results")
    parser.add_argument("--batch-size", type=int, help="Debugging override; not valid for paper results")
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args()

    config = read_config(args.config)
    if args.iterations is not None:
        config["iterations"] = args.iterations
        config["final_checkpoint_iteration"] = args.iterations
        config["debug_override"] = True
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
        config["debug_override"] = True
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers
    if config["expected_test_pairs"] != 100:
        raise ValueError("The paper protocol requires exactly 100 held-out test pairs")

    set_seed(config["seed"], config["deterministic"])
    device = torch.device(args.device)
    manifest = load_manifest(args.data)
    dataset = PairedTrainingDataset(manifest, seed=config["seed"], train=True)
    shuffle_generator = torch.Generator().manual_seed(config["seed"])
    model = SPST(args.variant).to(device)
    if model.lambda_d > 0 and config["lambda_d"] != model.lambda_d:
        raise ValueError("The variant and config specify different structural-loss weights")
    model.train()
    optimizer = torch.optim.Adam(
        model.learnable_parameters(),
        lr=config["learning_rate"],
        betas=(config["adam_beta1"], config["adam_beta2"]),
    )
    start_iteration = 0
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, config, require_final=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iteration = checkpoint["iteration"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump({"variant": args.variant, **config}, handle, indent=2)
    log_path = output_dir / "training_log.csv"
    log_exists = log_path.exists() and args.resume
    log_handle = log_path.open("a", newline="", encoding="utf-8")
    logger = csv.DictWriter(
        log_handle,
        fieldnames=["iteration", "total", "content", "style", "dino", "seconds"],
    )
    if not log_exists:
        logger.writeheader()

    start_time = time.perf_counter()
    iteration = start_iteration
    try:
        while iteration < config["iterations"]:
            epoch = iteration * config["batch_size"] // len(dataset)
            dataset.set_epoch(epoch)
            loader = DataLoader(
                dataset,
                batch_size=config["batch_size"],
                shuffle=True,
                num_workers=config["num_workers"],
                pin_memory=device.type == "cuda",
                drop_last=True,
                generator=shuffle_generator,
                worker_init_fn=seed_worker,
                persistent_workers=False,
            )
            for content, style in loader:
                if iteration >= config["iterations"]:
                    break
                iteration += 1
                content = content.to(device, non_blocking=True)
                style = style.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                generated = model(content, style)
                loss_c, loss_s, loss_d = training_losses(
                    model, generated, content, style
                )
                total = (
                    config["lambda_c"] * loss_c
                    + config["lambda_s"] * loss_s
                    + model.lambda_d * loss_d
                )
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Non-finite loss at iteration {iteration}")
                total.backward()
                optimizer.step()

                if iteration % config["log_interval"] == 0:
                    logger.writerow(
                        {
                            "iteration": iteration,
                            "total": total.item(),
                            "content": loss_c.item(),
                            "style": loss_s.item(),
                            "dino": loss_d.item(),
                            "seconds": time.perf_counter() - start_time,
                        }
                    )
                    log_handle.flush()
                    print(
                        f"[{args.variant}] {iteration}/{config['iterations']} "
                        f"total={total.item():.5f} c={loss_c.item():.5f} "
                        f"s={loss_s.item():.5f} d={loss_d.item():.5f}",
                        flush=True,
                    )
                if iteration % config["checkpoint_interval"] == 0:
                    save_checkpoint(
                        output_dir / f"checkpoint_{iteration:06d}.pth",
                        model, optimizer, iteration, config,
                    )
            epoch += 1
    finally:
        log_handle.close()

    final_path = output_dir / f"checkpoint_{config['iterations']:06d}.pth"
    save_checkpoint(final_path, model, optimizer, iteration, config)
    print(f"Saved final {args.variant} checkpoint: {final_path}")


if __name__ == "__main__":
    main()
