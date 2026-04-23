"""
Landmark dataset for emotion recognition.
Loads pre-extracted MediaPipe face landmarks and returns them with two views for contrastive learning.
"""

import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from emotion_recognition.landmark_indices import (
    EMOTION_LANDMARK_INDICES,
    NUM_LANDMARKS,
    NOSE_TIP_IDX,
    RIGHT_EYE_IDX,
    LEFT_EYE_IDX,
)


# ---------------------------------------------------------------------------
# Landmark Normalization
# ---------------------------------------------------------------------------

class LandmarkNormalizer:
    """
    Face-relative normalization of MediaPipe landmarks.

    Expects the landmark array to be ALREADY filtered to EMOTION_LANDMARK_INDICES,
    so anchor positions are the remapped indices from landmark_indices.py, not
    the raw MediaPipe IDs (1, 33, 263).
    """

    NOSE_TIP  = NOSE_TIP_IDX
    RIGHT_EYE = RIGHT_EYE_IDX
    LEFT_EYE  = LEFT_EYE_IDX

    def __call__(self, lmk: np.ndarray) -> np.ndarray:
        # lmk: (T, N, 3) where N = NUM_LANDMARKS
        # 1. Center each frame on nose tip
        nose = lmk[:, self.NOSE_TIP, :]
        lmk  = lmk - nose[:, np.newaxis, :]

        # 2. Scale-normalize by inter-ocular distance per frame
        right = lmk[:, self.RIGHT_EYE, :]
        left  = lmk[:, self.LEFT_EYE,  :]
        iod   = np.linalg.norm(right - left, axis=1, keepdims=True)  # (T, 1)
        lmk   = lmk / np.maximum(iod[:, np.newaxis, :], 1e-6)

        return lmk


# ---------------------------------------------------------------------------
# Landmark Augmentation
# ---------------------------------------------------------------------------

class AugmentedLandmarkView:
    """
    Produces two stochastically augmented views of a landmark sequence.

    Input:  (T_orig, N, 3) float32 tensor — filtered+normalized sequence
    Output: list of two (num_frames, N*3) tensors with independent augmentations

    Augmentation pipeline (applied independently per view):
      1. Temporal jitter:     random frame subsampling (different per view)
      2. Spatial noise:       small Gaussian perturbation on normalized coords
      3. Temporal masking:    zero out a random contiguous block of frames
      4. Coordinate dropout:  zero out a random subset of landmarks per view
    """

    def __init__(
        self,
        num_frames: int = 16,
        spatial_noise_std: float = 0.01,
        temporal_mask_prob: float = 0.5,
        temporal_mask_ratio: float = 0.25,
        coord_dropout_prob: float = 0.3,
        coord_dropout_ratio: float = 0.1,
    ):
        self.num_frames = num_frames
        self.spatial_noise_std = spatial_noise_std
        self.temporal_mask_prob = temporal_mask_prob
        self.temporal_mask_frames = max(1, int(num_frames * temporal_mask_ratio))
        self.coord_dropout_prob = coord_dropout_prob
        self.coord_dropout_n = max(1, int(NUM_LANDMARKS * coord_dropout_ratio))

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T_orig, 468, 3)
        T_orig = x.shape[0]

        # 1. Random temporal subsampling — core augmentation: each view gets
        #    different frames, forcing the model to learn temporal invariance.
        base = torch.linspace(0, T_orig - 1, self.num_frames)
        jitter_range = max(1, T_orig // self.num_frames // 2)
        jitter = (torch.rand(self.num_frames) * 2 - 1) * jitter_range
        idx = (base + jitter).clamp(0, T_orig - 1).long()
        x = x[idx]                               # (num_frames, 468, 3)

        # 2. Spatial noise on normalized face-relative coordinates
        x = x + torch.randn_like(x) * self.spatial_noise_std

        # Flatten to (T, 1404) for further augmentations
        x = x.view(self.num_frames, -1)          # (num_frames, 1404)

        # 3. Temporal masking: zero out a contiguous block of frames
        if torch.rand(1).item() < self.temporal_mask_prob:
            n = self.temporal_mask_frames
            start = torch.randint(0, max(1, self.num_frames - n + 1), (1,)).item()
            x[start:start + n] = 0.0

        # 4. Coordinate dropout: zero out random landmarks (all 3 coords)
        if torch.rand(1).item() < self.coord_dropout_prob:
            lmk_idx   = torch.randperm(NUM_LANDMARKS)[:self.coord_dropout_n]
            coord_idx = torch.cat([lmk_idx * 3 + c for c in range(3)])
            x[:, coord_idx] = 0.0

        return x

    def __call__(self, x: torch.Tensor) -> list:
        return [self._augment(x), self._augment(x)]


# ---------------------------------------------------------------------------
# Class-Balanced Batch Sampler
# ---------------------------------------------------------------------------

class EmotionBalancedSampler(Sampler):
    """
    Guarantees `samples_per_class` samples from each emotion class per batch.

    Recommended: batch_size=48, samples_per_class=8
      → 6 classes × 8 = 48 samples per batch
      → Each anchor sees 7 positives (vs ~2 with random sampling at batch=16)

    Note: use as `batch_sampler` in DataLoader (replaces batch_size/shuffle/drop_last).
    """

    def __init__(
        self,
        dataset,                  # LandmarkDataset
        batch_size: int,
        samples_per_class: int,
        seed: int = 42,
    ):
        assert batch_size % samples_per_class == 0, (
            f"batch_size ({batch_size}) must be divisible by samples_per_class ({samples_per_class})"
        )
        self.groups = dataset.get_emotion_groups()   # {label: [indices]}
        self.batch_size = batch_size
        self.K = samples_per_class
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        # Shuffle each class's indices at the start of every epoch
        shuffled = {
            lbl: self.rng.permutation(idx).tolist()
            for lbl, idx in self.groups.items()
        }
        pointers = {lbl: 0 for lbl in shuffled}

        while True:
            # Stop when any class runs out of samples
            if any(pointers[lbl] + self.K > len(shuffled[lbl]) for lbl in shuffled):
                break

            batch = []
            for lbl in self.groups.keys():
                p = pointers[lbl]
                batch.extend(shuffled[lbl][p:p + self.K])
                pointers[lbl] += self.K

            self.rng.shuffle(batch)   # shuffle within batch to avoid label ordering
            yield batch

    def __len__(self):
        min_class_size = min(len(v) for v in self.groups.values())
        batches_per_class = min_class_size // self.K
        return batches_per_class


# ---------------------------------------------------------------------------
# Uniform Temporal Sampling Helper
# ---------------------------------------------------------------------------

def _uniform_indices(total: int, n: int) -> np.ndarray:
    """Return n indices uniformly spread over [0, total)."""
    if total <= n:
        idx = np.arange(total)
        pad = np.full(n - total, total - 1)
        return np.concatenate([idx, pad])
    return np.linspace(0, total - 1, n, dtype=int)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LandmarkDataset(Dataset):
    """Load pre-extracted MediaPipe landmarks for SSL pretraining."""

    def __init__(
        self,
        csv_path: str,
        lmk_dir: str,
        split: Optional[str] = None,
        num_frames: int = 16,
        transform: Optional[Callable] = None,
        speaker_split_ratio: float = 0.8,
        seed: int = 42,
    ):
        if split is not None:
            assert split in ("train", "val"), f"split must be 'train' or 'val', got '{split}'"

        self.lmk_dir = Path(lmk_dir)
        self.num_frames = num_frames
        self.transform = transform
        self.normalizer = LandmarkNormalizer()

        df = pd.read_csv(csv_path)

        if split is not None:
            # Speaker-stratified split
            speakers = sorted(df["speaker_id"].unique())
            n_train = int(len(speakers) * speaker_split_ratio)
            train_speakers = set(speakers[:n_train])
            val_speakers = set(speakers[n_train:])

            if split == "train":
                mask = df["speaker_id"].isin(train_speakers)
            else:
                mask = df["speaker_id"].isin(val_speakers)
            df = df[mask].reset_index(drop=True)

        # Build emotion-to-index mapping
        all_emotions = sorted(df["emotion"].unique())
        self._class_names: List[str] = all_emotions
        self._emotion_to_idx: Dict[str, int] = {e: i for i, e in enumerate(all_emotions)}

        # Filter rows where .npy file exists
        valid_rows = []
        missing = 0
        for _, row in df.iterrows():
            stem = Path(row["full_path"]).stem
            npy_path = self.lmk_dir / f"{stem}.lmk.npy"
            if npy_path.exists():
                valid_rows.append({
                    "npy_path": str(npy_path),
                    "label": self._emotion_to_idx[row["emotion"]],
                    "speaker_id": row["speaker_id"],
                    "emotion": row["emotion"],
                })
            else:
                missing += 1

        if missing > 0:
            warnings.warn(
                f"LandmarkDataset [{split}]: {missing} .npy files not found. "
                f"Run extract_landmarks.py first.",
                RuntimeWarning,
                stacklevel=2,
            )

        self._rows: List[dict] = valid_rows
        if split is None:
            speakers = sorted({row["speaker_id"] for row in valid_rows})
            speaker_count = len(speakers)
        else:
            speaker_count = len(train_speakers if split == 'train' else val_speakers)

        print(
            f"LandmarkDataset [{split or 'all'}]: {len(self._rows)} samples "
            f"({speaker_count} speakers, {len(self._class_names)} classes)"
        )

    @property
    def class_names(self) -> List[str]:
        return self._class_names

    @property
    def num_classes(self) -> int:
        return len(self._class_names)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int):
        """Returns: (index, views, label) where views is a list of (T, INPUT_DIM) tensors."""
        row = self._rows[index]
        lmk = np.load(row["npy_path"])                        # (T_orig, 468, 3)
        lmk = lmk[:, EMOTION_LANDMARK_INDICES, :]             # (T_orig, N, 3)

        # Normalize face-relative (deterministic — same for both views)
        lmk = self.normalizer(lmk)                            # (T_orig, N, 3)

        lmk_tensor = torch.from_numpy(lmk).float()  # (T_orig, 468, 3)

        if self.transform is not None:
            # Transform receives full sequence and handles subsampling internally
            views = self.transform(lmk_tensor)
        else:
            # Uniform subsampling + flatten for non-augmented use (probing, t-SNE)
            T_orig = lmk_tensor.shape[0]
            idx = _uniform_indices(T_orig, self.num_frames)
            sub = lmk_tensor[idx].view(self.num_frames, -1)   # (T, 1404)
            views = [sub, sub.clone()]

        return index, views, row["label"]

    def get_emotion_groups(self) -> Dict[int, List[int]]:
        """Return {emotion_idx: [dataset_indices]}."""
        groups: Dict[int, List[int]] = {i: [] for i in range(self.num_classes)}
        for i, row in enumerate(self._rows):
            groups[row["label"]].append(i)
        return groups


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------

def collate_landmark(batch):
    """Collate (index, views, label) tuples into batched tensors."""
    indexes = torch.tensor([b[0] for b in batch], dtype=torch.long)
    labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
    n_views = len(batch[0][1])
    views = [torch.stack([b[1][v] for b in batch]) for v in range(n_views)]
    return indexes, views, labels


# ---------------------------------------------------------------------------
# DataLoader Factory
# ---------------------------------------------------------------------------

def build_landmark_dataloader(
    csv_path,
    lmk_dir: str = None,
    split: Optional[str] = None,
    num_frames: int = 16,
    transform: Optional[Callable] = None,
    speaker_split_ratio: float = 0.8,
    seed: int = 42,
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = True,
    use_balanced_sampler: bool = False,
    samples_per_class: int = 8,
):
    """Build a DataLoader for landmark SSL pretraining."""
    ds = LandmarkDataset(
        csv_path=csv_path,
        lmk_dir=lmk_dir,
        split=split,
        num_frames=num_frames,
        transform=transform,
        speaker_split_ratio=speaker_split_ratio,
        seed=seed,
    )

    if use_balanced_sampler:
        sampler = EmotionBalancedSampler(
            dataset=ds,
            batch_size=batch_size,
            samples_per_class=samples_per_class,
            seed=seed,
        )
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_landmark,
            persistent_workers=num_workers > 0,
        )
    else:
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            collate_fn=collate_landmark,
            persistent_workers=num_workers > 0,
        )

    return loader, ds.num_classes
