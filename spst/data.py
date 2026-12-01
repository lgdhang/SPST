"""Dataset manifests, deterministic pairing, and reproducible image transforms."""

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .model import IMAGENET_MEAN, IMAGENET_STD


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def list_images(directory) -> List[Path]:
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.as_posix(),
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path) -> Dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("version") != 1:
        raise ValueError("Unsupported or missing manifest version")
    expected = manifest["expected_counts"]
    if len(manifest["train_content"]) != expected["train_content"]:
        raise ValueError("Training content count does not match the manifest")
    if len(manifest["train_style"]) != expected["train_style"]:
        raise ValueError("Training style count does not match the manifest")
    if len(manifest["test_pairs"]) != expected["test_pairs"]:
        raise ValueError("Test-pair count does not match the manifest")
    return manifest


class PairedTrainingDataset(Dataset):
    """Cycles content images and uses a seeded, independently paired style image."""

    def __init__(self, manifest: Dict, seed: int = 42, train: bool = True):
        self.content_paths = manifest["train_content"]
        self.style_paths = manifest["train_style"]
        self.seed = seed
        self.train = train
        self.epoch = 0
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    (256, 256),
                    scale=(0.6, 1.0),
                    ratio=(0.75, 4.0 / 3.0),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ]
        )
        self.eval_transform = transforms.Compose(
            [
                transforms.Resize((256, 256), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ]
        )

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.content_paths)

    def _style_index(self, index: int):
        # Independent of DataLoader worker scheduling and random module state.
        rng = random.Random(self.seed + self.epoch * 1_000_003 + index * 97_409)
        return rng.randrange(len(self.style_paths))

    def _transform(self, image: Image.Image, index: int, style: bool):
        if not self.train:
            return self.normalize(self.eval_transform(image))
        local_seed = self.seed + self.epoch * 1_000_003 + index * 104_729 + int(style) * 7_919
        random_state = random.getstate()
        random.seed(local_seed)
        try:
            # fork_rng restores the CPU RNG state and does not alter CUDA RNGs.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(local_seed)
                tensor = self.train_transform(image)
        finally:
            random.setstate(random_state)
        return self.normalize(tensor)

    def __getitem__(self, index: int):
        style_index = self._style_index(index)
        with Image.open(self.content_paths[index]) as image:
            content = self._transform(image.convert("RGB"), index, style=False)
        with Image.open(self.style_paths[style_index]) as image:
            style = self._transform(image.convert("RGB"), index, style=True)
        return content, style


class PairDataset(Dataset):
    """Reads the fixed test manifest; never substitutes or silently skips pairs."""

    def __init__(self, pairs: List[Dict]):
        self.pairs = pairs
        ids = [pair["pair_id"] for pair in pairs]
        if len(ids) != len(set(ids)):
            raise ValueError("pair_id values must be unique")
        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 256), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index: int):
        pair = self.pairs[index]
        with Image.open(pair["content"]) as image:
            content = self.transform(image.convert("RGB"))
        with Image.open(pair["style"]) as image:
            style = self.transform(image.convert("RGB"))
        return pair["pair_id"], content, style
