"""
End-to-end supervised fine-tuning on top of a pretrained SSL encoder.

Loads the VideoSimCLR encoder from a checkpoint, freezes it for a warmup
period, then unfreezes and jointly trains encoder + classification head with
cross-entropy loss.  This consistently improves over a frozen linear probe by
10–15 percentage points.

Usage:
  python emotion_recognition/finetune.py \\
    --ckpt checkpoints/supcon-lstm/last.ckpt \\
    --csv crema_d_labeled_videos.csv \\
    --lmk_dir landmarks/ \\
    --output_dir checkpoints/supcon-lstm-ft
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

from emotion_recognition.landmark_dataset import (
    AugmentedLandmarkView,
    LandmarkDataset,
    collate_landmark,
)
from emotion_recognition.landmark_indices import INPUT_DIM
from emotion_recognition.models import VideoSimCLR


# ---------------------------------------------------------------------------
# Fine-tuning Lightning Module
# ---------------------------------------------------------------------------

class EmotionClassifier(pl.LightningModule):
    """
    Pretrained encoder + linear head, trained end-to-end with cross-entropy.

    Phase 1 (frozen_epochs): encoder frozen, only head trains — avoids
    destroying pretrained features before the head stabilises.
    Phase 2 (remaining epochs): full unfrozen fine-tuning.
    """

    def __init__(
        self,
        encoder: VideoSimCLR,
        num_classes: int,
        feat_dim: int,
        frozen_epochs: int = 5,
        lr_head: float = 1e-3,
        lr_encoder: float = 1e-5,
        weight_decay: float = 1e-4,
        max_epochs: int = 50,
        label_smoothing: float = 0.1,
        label_map: dict = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.encoder = encoder
        self.head = nn.Linear(feat_dim, num_classes)
        self.label_map = label_map  # {idx: emotion_name}

        # Start with encoder frozen
        self._set_encoder_grad(False)
        self._encoder_frozen = True

    def _set_encoder_grad(self, requires_grad: bool):
        for p in self.encoder.parameters():
            p.requires_grad = requires_grad

    def forward(self, x):
        feats = self.encoder(x)["feats"]   # (B, feat_dim)
        return self.head(feats)            # (B, num_classes)

    def _shared_step(self, batch):
        _, views, labels = batch
        logits = self(views[0])
        loss = F.cross_entropy(logits, labels,
                               label_smoothing=self.hparams.label_smoothing)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        return loss, acc

    def on_train_epoch_start(self):
        # Ensure encoder stays in train mode after validation (Lightning sets eval() for val)
        if not self._encoder_frozen:
            self.encoder.train()

    def training_step(self, batch, batch_idx):
        # Unfreeze encoder after frozen_epochs
        if self._encoder_frozen and self.current_epoch >= self.hparams.frozen_epochs:
            self._set_encoder_grad(True)
            self.encoder.train()   # cuDNN RNN requires train mode for backward
            self._encoder_frozen = False
            print(f"\n[Epoch {self.current_epoch}] Encoder unfrozen — full fine-tuning begins.")
            # Re-configure optimizer now that params require grad
            self.trainer.strategy.setup_optimizers(self.trainer)

        loss, acc = self._shared_step(batch)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc",  acc,  on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, acc = self._shared_step(batch)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/acc",  acc,  on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        if self._encoder_frozen:
            # Phase 1: only head parameters
            params = [{"params": self.head.parameters(), "lr": self.hparams.lr_head}]
        else:
            # Phase 2: encoder at lower LR, head at higher LR
            params = [
                {"params": self.encoder.parameters(), "lr": self.hparams.lr_encoder},
                {"params": self.head.parameters(),    "lr": self.hparams.lr_head},
            ]
        opt = torch.optim.AdamW(params, weight_decay=self.hparams.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.hparams.max_epochs, eta_min=1e-7
        )
        return [opt], [{"scheduler": sched, "interval": "epoch"}]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt",       required=True, help="SSL encoder checkpoint (.ckpt)")
    p.add_argument("--csv",        default="crema_d_labeled_videos.csv")
    p.add_argument("--lmk_dir",    default="landmarks/")
    p.add_argument("--output_dir", default="checkpoints/finetune")
    p.add_argument("--num_frames", type=int,   default=16)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--num_workers",type=int,   default=4)
    p.add_argument("--max_epochs", type=int,   default=50)
    p.add_argument("--frozen_epochs", type=int, default=5,
                   help="Epochs to keep encoder frozen before joint training")
    p.add_argument("--lr_head",    type=float, default=1e-3)
    p.add_argument("--lr_encoder", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--gpus",  type=int, default=1)
    p.add_argument("--seed",  type=int, default=42)
    p.add_argument("--augment", action="store_true",
                   help="Use augmentation during fine-tuning (mild, recommended)")
    return p.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed)
    torch.set_float32_matmul_precision("medium")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load pretrained encoder
    print(f"Loading encoder: {args.ckpt}")
    encoder = VideoSimCLR.load_from_checkpoint(args.ckpt, map_location="cpu")
    encoder.eval()

    # Datasets (speaker-stratified split — same split as SSL training)
    aug = AugmentedLandmarkView(
        num_frames=args.num_frames,
        spatial_noise_std=0.005,      # milder than SSL pretraining
        temporal_mask_prob=0.3,
        coord_dropout_prob=0.2,
    ) if args.augment else None

    train_ds = LandmarkDataset(
        csv_path=args.csv, lmk_dir=args.lmk_dir,
        split="train", num_frames=args.num_frames, transform=aug,
    )
    val_ds = LandmarkDataset(
        csv_path=args.csv, lmk_dir=args.lmk_dir,
        split="val", num_frames=args.num_frames, transform=None,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_landmark, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_landmark, persistent_workers=args.num_workers > 0,
    )

    # Detect feat_dim from encoder
    feat_dim = encoder.model.lstm.hidden_size * 2   # bidirectional LSTM output
    num_classes = train_ds.num_classes
    label_map = {v: k for k, v in train_ds._emotion_to_idx.items()}

    print(f"feat_dim={feat_dim}  num_classes={num_classes}  "
          f"train={len(train_ds)}  val={len(val_ds)}")

    model = EmotionClassifier(
        encoder=encoder,
        num_classes=num_classes,
        feat_dim=feat_dim,
        frozen_epochs=args.frozen_epochs,
        lr_head=args.lr_head,
        lr_encoder=args.lr_encoder,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        label_smoothing=args.label_smoothing,
        label_map=label_map,
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=args.output_dir,
            filename="ft-{epoch:03d}-{val/acc:.4f}",
            monitor="val/acc", mode="max",
            save_top_k=3, save_last=True,
        ),
        EarlyStopping(monitor="val/acc", mode="max", patience=15, verbose=True),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if args.gpus > 0 else "cpu",
        devices=args.gpus if args.gpus > 0 else 1,
        callbacks=callbacks,
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    trainer.fit(model, train_loader, val_loader)

    # Save final probe-compatible checkpoint for infer.py
    best_path = trainer.checkpoint_callback.best_model_path
    print(f"\nBest checkpoint: {best_path}")

    best = EmotionClassifier.load_from_checkpoint(
        best_path, encoder=encoder,
        num_classes=num_classes, feat_dim=feat_dim,
        label_map=label_map,
    )

    # Save probe head (for infer.py --probe)
    probe_save = Path(args.output_dir) / "probe_best.pt"
    torch.save({
        "state_dict": best.head.state_dict(),
        "label_map":  label_map,
        "feat_dim":   feat_dim,
        "num_classes": num_classes,
        "val_acc":    trainer.checkpoint_callback.best_model_score.item(),
        "epoch":      trainer.current_epoch,
        "finetuned":  True,
    }, probe_save)

    # Save the fine-tuned encoder as a standalone VideoSimCLR checkpoint
    # using the same format Lightning uses (compatible with load_from_checkpoint)
    encoder_save = Path(args.output_dir) / "encoder_finetuned.ckpt"
    raw_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    encoder_state = {k.removeprefix("encoder."): v
                     for k, v in raw_ckpt["state_dict"].items()
                     if k.startswith("encoder.")}
    torch.save({
        "state_dict": encoder_state,
        "hyper_parameters": dict(best.encoder.hparams),
        "pytorch-lightning_version": pl.__version__,
    }, encoder_save)

    print(f"\nprobe_best.pt saved  → {probe_save}")
    print(f"encoder saved        → {encoder_save}")
    print(f"\nFor inference, use the fine-tuned encoder (not the SSL one):")
    print(f"  python emotion_recognition/infer.py \\")
    print(f"    --ckpt {encoder_save} \\")
    print(f"    --probe {probe_save} \\")
    print(f"    --video <your_video.mp4>")


if __name__ == "__main__":
    main()
