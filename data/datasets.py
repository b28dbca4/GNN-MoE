"""
Dataset loading for Domain Generalization benchmarks.

From-scratch implementation that does NOT depend on DomainBed.
Supports: PACS, VLCS, OfficeHome, TerraIncognita, DomainNet.

Each dataset is organized as:
    data_dir/DatasetName/domain_name/class_name/image.jpg

The loader creates train/val/test splits using leave-one-domain-out protocol.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from PIL import Image
import random
import math
from typing import Tuple, List, Dict, Any


# ============================================================
# Data Augmentation (standard for DG)
# ============================================================

def get_transforms(train: bool = True, image_size: int = 224):
    """Standard augmentation used in DG literature."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],   # CLIP stats
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])


# ============================================================
# Single-Domain Dataset
# ============================================================

class DomainDataset(Dataset):
    """
    Dataset for a single domain.

    Expects directory structure:
        root/class_name/image_file.jpg
    """

    def __init__(self, root: str, transform=None, class_to_idx: dict = None):
        self.root = root
        self.transform = transform
        self.samples = []
        self.class_to_idx = class_to_idx or {}

        # Discover classes
        if not self.class_to_idx:
            classes = sorted([
                d for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
            ])
            self.class_to_idx = {c: i for i, c in enumerate(classes)}

        # Collect all image paths
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = os.path.join(root, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                if self._is_image(fname):
                    path = os.path.join(class_dir, fname)
                    self.samples.append((path, class_idx))

    def _is_image(self, fname: str) -> bool:
        ext = fname.lower().split('.')[-1]
        return ext in {'jpg', 'jpeg', 'png', 'bmp', 'webp'}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# ============================================================
# Multi-Domain DG Dataset
# ============================================================

class DGDataset:
    """
    Domain Generalization dataset manager.

    Handles:
      - Loading all domains
      - Leave-one-domain-out splits
      - Train/val splitting within source domains
    """

    # Dataset directory name mappings
    # "subdir_candidates": possible root folder names (different download sources use different names)
    # "domain_candidates": for each domain, list possible folder names
    DATASET_DIRS = {
        "PACS": {
            "subdir_candidates": ["PACS", "pacs"],
            "domain_candidates": [
                ["photo"],
                ["art_painting", "art"],
                ["cartoon"],
                ["sketch"],
            ],
        },
        "VLCS": {
            "subdir_candidates": ["VLCS", "vlcs"],
            "domain_candidates": [
                ["VOC2007", "PASCAL"],
                ["LabelMe", "LABELME"],
                ["Caltech101", "CALTECH"],
                ["SUN09", "SUN"],
            ],
        },
        "OfficeHome": {
            "subdir_candidates": ["office_home", "OfficeHome", "officehome", "Office-Home"],
            "domain_candidates": [
                ["Art"],
                ["Clipart"],
                ["Product"],
                ["Real World", "Real_World", "RealWorld", "Real"],
            ],
        },
        "TerraIncognita": {
            "subdir_candidates": ["terra_incognita", "TerraIncognita"],
            "domain_candidates": [
                ["location_100", "L100"],
                ["location_38", "L38"],
                ["location_43", "L43"],
                ["location_46", "L46"],
            ],
        },
        "DomainNet": {
            "subdir_candidates": ["domain_net", "DomainNet", "domainnet"],
            "domain_candidates": [
                ["clipart"],
                ["infograph"],
                ["painting"],
                ["quickdraw"],
                ["real"],
                ["sketch"],
            ],
        },
        "CUB-DG": {
            "subdir_candidates": ["CUB-DG", "CUB_DG", "cub_dg", "cub-dg"],
            "domain_candidates": [
                ["Art", "art"],
                ["Cartoon", "cartoon"],
                ["Paint", "paint", "Painting"],
                ["Photo", "photo"],
            ],
        },
        "Digits_DG": {
            "subdir_candidates": ["Digits_DG", "digits_dg", "Digits-DG", "digits"],
            "domain_candidates": [
                ["mnist", "MNIST"],
                ["mnist_m", "MNIST-M", "mnist-m"],
                ["svhn", "SVHN"],
                ["syn", "SYN", "synth"],
            ],
        },
    }

    def __init__(
        self,
        dataset_name: str,
        data_dir: str,
        test_domain: int,
        val_fraction: float = 0.2,
        image_size: int = 224,
        seed: int = 0,
    ):
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        self.test_domain = test_domain
        self.val_fraction = val_fraction

        info = self.DATASET_DIRS[dataset_name]

        # Resolve actual base directory (try each candidate)
        self.base_dir = self._resolve_base_dir(data_dir, info["subdir_candidates"])

        # Resolve actual domain directories (try each candidate name)
        self.domain_names = []
        self.domain_dirs = []
        for domain_candidates in info["domain_candidates"]:
            found = False
            for candidate in domain_candidates:
                candidate_path = os.path.join(self.base_dir, candidate)
                if os.path.isdir(candidate_path):
                    self.domain_names.append(candidate)
                    self.domain_dirs.append(candidate_path)
                    found = True
                    break
            if not found:
                # Use first candidate name as fallback (will error later if truly missing)
                self.domain_names.append(domain_candidates[0])
                self.domain_dirs.append(os.path.join(self.base_dir, domain_candidates[0]))

        # Transforms
        self.train_transform = get_transforms(train=True, image_size=image_size)
        self.test_transform = get_transforms(train=False, image_size=image_size)

        # Discover shared class vocabulary
        self.class_to_idx = self._discover_classes()
        self.num_classes = len(self.class_to_idx)

        # Build separate train/eval views so validation source splits use
        # deterministic eval transforms instead of stochastic augmentation.
        self.domain_train_datasets = {}
        self.domain_eval_datasets = {}
        for i, domain_dir in enumerate(self.domain_dirs):
            if not os.path.isdir(domain_dir):
                raise FileNotFoundError(
                    f"Domain directory not found: {domain_dir}\n"
                    f"Please download the {dataset_name} dataset first.\n"
                    f"Run: python scripts/download_data.py --data_dir {data_dir} --dataset {dataset_name}"
                )
            self.domain_train_datasets[i] = DomainDataset(
                domain_dir, transform=self.train_transform, class_to_idx=self.class_to_idx
            )
            self.domain_eval_datasets[i] = DomainDataset(
                domain_dir, transform=self.test_transform, class_to_idx=self.class_to_idx
            )

        # Create splits
        self.train_dataset, self.val_dataset, self.test_dataset = \
            self._create_splits(seed)

        print(f"\n[Dataset] {dataset_name}")
        print(f"  Base dir: {self.base_dir}")
        print(f"  Domains: {self.domain_names}")
        print(f"  Test domain: {self.domain_names[test_domain]} (idx={test_domain})")
        print(f"  Classes: {self.num_classes}")
        print(f"  Train: {len(self.train_dataset)}, Val: {len(self.val_dataset)}, "
              f"Test: {len(self.test_dataset)}")

    @staticmethod
    def _resolve_base_dir(data_dir, subdir_candidates):
        """Try each candidate subdirectory name and return the first that exists."""
        for candidate in subdir_candidates:
            path = os.path.join(data_dir, candidate)
            if os.path.isdir(path):
                return path
        # None found, return the first candidate (will fail later with helpful error)
        return os.path.join(data_dir, subdir_candidates[0])

    def _discover_classes(self) -> dict:
        """Find shared class names across all domains."""
        all_classes = set()
        for domain_dir in self.domain_dirs:
            if os.path.isdir(domain_dir):
                classes = [
                    d for d in os.listdir(domain_dir)
                    if os.path.isdir(os.path.join(domain_dir, d))
                ]
                if not all_classes:
                    all_classes = set(classes)
                else:
                    all_classes &= set(classes)  # intersection

        return {c: i for i, c in enumerate(sorted(all_classes))}

    def _create_splits(self, seed: int) -> Tuple[Dataset, Dataset, Dataset]:
        """
        Create train/val/test splits using leave-one-domain-out.

        Test = entire test domain
        Train/Val = remaining domains split by val_fraction
        """
        # Test set: entire held-out target domain with deterministic transform.
        test_ds = self.domain_eval_datasets[self.test_domain]

        # Source domains: everything else
        source_train_datasets = []
        source_val_datasets = []
        for i in range(len(self.domain_names)):
            if i != self.test_domain:
                source_train_datasets.append(self.domain_train_datasets[i])
                source_val_datasets.append(self.domain_eval_datasets[i])

        # Combine source domains. The paired datasets have identical ordering
        # because they share class_to_idx and deterministic sorted file walks.
        combined_train_source = ConcatDataset(source_train_datasets)
        combined_val_source = ConcatDataset(source_val_datasets)

        # Split into train/val
        total = len(combined_train_source)
        val_size = int(total * self.val_fraction)
        train_size = total - val_size

        # Deterministic split
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(total, generator=generator).tolist()

        train_indices = indices[:train_size]
        val_indices = indices[train_size:]

        train_ds = Subset(combined_train_source, train_indices)
        val_ds = Subset(combined_val_source, val_indices)

        return train_ds, val_ds, test_ds

    def get_dataloaders(
        self,
        batch_size: int = 32,
        num_workers: int = 4,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        persistent_workers: bool = True,
        prefetch_factor: int = 2,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create DataLoaders for train/val/test.

        When `distributed` is True, each split is sharded with a DistributedSampler
        (train shuffled, val/test not). The samplers are stored on `self` so the
        caller can invoke `self.train_sampler.set_epoch(epoch)` each epoch.
        Existing single-GPU callers (just batch_size/num_workers) are unaffected.
        """
        # Build samplers (None => default sampler/shuffle behavior)
        if distributed:
            self.train_sampler = DistributedSampler(
                self.train_dataset, num_replicas=world_size, rank=rank,
                shuffle=True, drop_last=True,
            )
            self.val_sampler = DistributedSampler(
                self.val_dataset, num_replicas=world_size, rank=rank,
                shuffle=False, drop_last=False,
            )
            self.test_sampler = DistributedSampler(
                self.test_dataset, num_replicas=world_size, rank=rank,
                shuffle=False, drop_last=False,
            )
        else:
            self.train_sampler = None
            self.val_sampler = None
            self.test_sampler = None

        # persistent_workers / prefetch_factor are only valid with num_workers > 0
        loader_kwargs: Dict[str, Any] = {"pin_memory": True}
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = persistent_workers
            loader_kwargs["prefetch_factor"] = prefetch_factor

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=(self.train_sampler is None),
            sampler=self.train_sampler,
            num_workers=num_workers,
            drop_last=True,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=self.val_sampler,
            num_workers=num_workers,
            **loader_kwargs,
        )
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=self.test_sampler,
            num_workers=num_workers,
            **loader_kwargs,
        )
        return train_loader, val_loader, test_loader
