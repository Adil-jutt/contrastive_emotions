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
from torch.utils.data import DataLoader, Dataset


def _uniform_indices(total: int, n: int) -> np.ndarray:
    """Return n indices uniformly spread over [0, total)."""
    if total <= n:
        idx = np.arange(total)
        pad = np.full(n - total, total - 1)
        return np.concatenate([idx, pad])
    return np.linspace(0, total - 1, n, dtype=int)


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
        """Returns: (index, views, label) where views is a list of (T, 1404) tensors."""
        row = self._rows[index]
        lmk = np.load(row["npy_path"])  # (T_orig, 468, 3)

        # Sub-sample to num_frames
        T_orig = lmk.shape[0]
        idx = _uniform_indices(T_orig, self.num_frames)
        lmk = lmk[idx]  # (num_frames, 468, 3)

        lmk_tensor = torch.from_numpy(lmk).float()  # (T, 468, 3)
        T = lmk_tensor.shape[0]
        lmk_tensor = lmk_tensor.view(T, -1)  # (T, 1404)

        if self.transform is not None:
            views = self.transform(lmk_tensor)
        else:
            # For SimCLR, we need two views; duplicate if no augmentation
            views = [lmk_tensor, lmk_tensor.clone()]

        return index, views, row["label"]

    def get_emotion_groups(self) -> Dict[int, List[int]]:
        """Return {emotion_idx: [dataset_indices]}."""
        groups: Dict[int, List[int]] = {i: [] for i in range(self.num_classes)}
        for i, row in enumerate(self._rows):
            groups[row["label"]].append(i)
        return groups


def collate_landmark(batch):
    """Collate (index, views, label) tuples into batched tensors."""
    indexes = torch.tensor([b[0] for b in batch], dtype=torch.long)
    labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
    n_views = len(batch[0][1])
    views = [torch.stack([b[1][v] for b in batch]) for v in range(n_views)]
    return indexes, views, labels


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
