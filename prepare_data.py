"""Create the exact training and held-out test manifests used by all experiments."""

import argparse
import json
import random
from pathlib import Path

from spst.data import list_images, sha256


def select(paths, count, rng, label):
    if len(paths) < count:
        raise ValueError(f"{label}: found {len(paths)} images, but {count} are required")
    return [str(path) for path in rng.sample(paths, count)]


def assert_disjoint(reference_paths, test_paths, label):
    reference_hashes = {sha256(Path(path)) for path in reference_paths}
    duplicates = [path for path in test_paths if sha256(Path(path)) in reference_hashes]
    if duplicates:
        raise ValueError(f"{label} overlaps the training pool; first duplicate: {duplicates[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-content-dir", required=True)
    parser.add_argument("--train-style-dir", required=True)
    parser.add_argument("--test-content-dir", required=True)
    parser.add_argument("--test-style-dir", required=True)
    parser.add_argument("--train-content-count", type=int, default=12000)
    parser.add_argument("--train-style-count", type=int, default=6000)
    parser.add_argument("--test-pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="configs/data_manifest.json")
    args = parser.parse_args()

    roots = [Path(value).resolve() for value in (
        args.train_content_dir, args.train_style_dir,
        args.test_content_dir, args.test_style_dir,
    )]
    if len(set(roots)) != len(roots):
        raise ValueError("Use four distinct train/test content/style directories")

    content_rng = random.Random(args.seed)
    style_rng = random.Random(args.seed + 1)
    test_rng = random.Random(args.seed + 2)
    train_content = select(
        list_images(roots[0]), args.train_content_count, content_rng, "Training content"
    )
    train_style = select(
        list_images(roots[1]), args.train_style_count, style_rng, "Training style"
    )
    test_content = select(
        list_images(roots[2]), args.test_pairs, test_rng, "Test content"
    )
    test_style = select(
        list_images(roots[3]), args.test_pairs, test_rng, "Test style"
    )
    assert_disjoint(train_content, test_content, "Test content")
    assert_disjoint(train_style, test_style, "Test style")

    # Independently sampled content/style lists are shuffled once and zipped.
    # There are no validation images and no ground-truth stylized outputs.
    test_rng.shuffle(test_style)
    test_pairs = [
        {"pair_id": f"pair_{index:03d}", "content": content, "style": style}
        for index, (content, style) in enumerate(zip(test_content, test_style))
    ]
    manifest = {
        "version": 1,
        "seed": args.seed,
        "source": {
            "train_content": "MS-COCO 2017 natural images",
            "train_style": "WikiArt artistic images",
            "test_content": "held-out natural images",
            "test_style": "held-out artistic images",
        },
        "expected_counts": {
            "train_content": args.train_content_count,
            "train_style": args.train_style_count,
            "test_pairs": args.test_pairs,
        },
        "selection_protocol": (
            "Seeded sampling without replacement from sorted file lists; SHA-256 "
            "train/test disjointness checks; independently shuffled test styles "
            "zipped with test content; fixed pair_id filenames."
        ),
        "train_content": train_content,
        "train_style": train_style,
        "test_pairs": test_pairs,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {output} with {len(test_pairs)} fixed, held-out test pairs")


if __name__ == "__main__":
    main()
