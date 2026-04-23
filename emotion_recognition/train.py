"""
Training script for VideoSimCLR with landmark sequences.
Supervised Contrastive Learning for emotion clustering.

Key design decisions:
  1. AugmentedLandmarkView: two independently jittered views (temporal + spatial)
  2. LandmarkNormalizer: face-relative coordinates (nose-centered, IOD-scaled)
  3. EmotionBalancedSampler: guarantees K samples/class per batch (6×8=48)
  4. LinearProbeCallback: frozen-encoder linear accuracy every N epochs (true metric)
  5. Velocity branch in model: frame differences encode facial dynamics

Usage (recommended):
  python emotion_recognition/train.py \\
    --csv crema_d_labeled_videos.csv --lmk_dir landmarks/ \\
    --loss_type supcon --temperature 0.07 \\
    --batch_size 48 --samples_per_class 8 --balanced_sampler \\
    --max_epochs 100 --save_tsne --probe_eval_every 10
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from emotion_recognition.landmark_dataset import (
    AugmentedLandmarkView,
    LandmarkDataset,
    build_landmark_dataloader,
    collate_landmark,
)
from emotion_recognition.landmark_indices import INPUT_DIM
from emotion_recognition.models import create_video_ssl_model
from emotion_recognition.plot_tsne import run_tsne, plot_tsne


# ---------------------------------------------------------------------------
# Linear Probe Callback
# ---------------------------------------------------------------------------

class LinearProbeCallback(pl.Callback):
    """
    Every `eval_every_n` epochs: freeze the encoder, train a linear classifier
    for `probe_epochs` epochs on the train split, then report val accuracy.

    This is the ground-truth metric for whether embeddings capture emotion.
    t-SNE and cluster metrics can look good while linear accuracy is near chance;
    this callback prevents that false positive.

    Uses `["feats"]` (768D pooled LSTM output) — NOT the 128D projected `z`.
    The projection head is for contrastive loss only; the features are for downstream.
    """

    def __init__(
        self,
        train_dataset: LandmarkDataset,
        val_dataset: LandmarkDataset,
        num_classes: int,
        batch_size: int,
        num_workers: int,
        probe_epochs: int = 20,
        probe_lr: float = 1e-2,
        eval_every_n: int = 10,
        save_dir: str = None,
    ):
        # Use plain DataLoaders (no balanced sampler, no augmentation)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_landmark,
            persistent_workers=num_workers > 0,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_landmark,
            persistent_workers=num_workers > 0,
        )
        self.num_classes = num_classes
        self.probe_epochs = probe_epochs
        self.probe_lr = probe_lr
        self.eval_every_n = eval_every_n
        self.save_dir = save_dir
        self.best_acc = 0.0
        # {idx: emotion_name} for saving alongside the probe
        self.label_map = {v: k for k, v in train_dataset._emotion_to_idx.items()}

    @torch.no_grad()
    def _extract_features(self, pl_module, loader):
        device = pl_module.device
        all_feats, all_labels = [], []
        for _, views, labels in loader:
            x = views[0].to(device)
            feats = pl_module(x)["feats"]   # (B, lstm_hidden*2)
            all_feats.append(feats.cpu())
            all_labels.append(labels)
        return torch.cat(all_feats), torch.cat(all_labels)

    def on_train_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.eval_every_n != 0:
            return

        device = pl_module.device
        pl_module.eval()

        # Extract frozen features
        train_feats, train_labels = self._extract_features(pl_module, self.train_loader)
        val_feats,   val_labels   = self._extract_features(pl_module, self.val_loader)

        feat_dim = train_feats.shape[1]

        # Train linear probe (features already extracted — no backprop through encoder)
        probe = nn.Linear(feat_dim, self.num_classes).to(device)
        opt = torch.optim.Adam(probe.parameters(), lr=self.probe_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.probe_epochs, eta_min=1e-5)

        # Mini-batch training for better convergence
        n = train_feats.shape[0]
        mb = min(256, n)
        probe.train()
        for _ in range(self.probe_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, mb):
                idx = perm[start:start + mb]
                logits = probe(train_feats[idx].to(device))
                loss = F.cross_entropy(logits, train_labels[idx].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        # Evaluate on val split
        probe.eval()
        with torch.no_grad():
            val_logits = probe(val_feats.to(device))
            preds = val_logits.argmax(dim=1).cpu()
            acc = (preds == val_labels).float().mean().item()

        pl_module.log("probe/val_acc", acc, on_epoch=True, prog_bar=True, sync_dist=True)
        print(f"\n[Epoch {trainer.current_epoch}] Linear probe val accuracy: {acc * 100:.1f}%")

        # Save probe when it beats the best so far
        if self.save_dir and acc > self.best_acc:
            self.best_acc = acc
            save_path = Path(self.save_dir) / "probe_best.pt"
            torch.save({
                "state_dict": probe.state_dict(),
                "label_map": self.label_map,
                "feat_dim": feat_dim,
                "num_classes": self.num_classes,
                "val_acc": acc,
                "epoch": trainer.current_epoch,
            }, save_path)
            print(f"  → Best probe saved ({acc * 100:.1f}%) → {save_path}")

        pl_module.train()


# ---------------------------------------------------------------------------
# t-SNE Callback
# ---------------------------------------------------------------------------

class TsnePlottingCallback(pl.Callback):
    """Save t-SNE plots after every training epoch with emotion clustering quality metrics."""

    def __init__(
        self,
        dataset: LandmarkDataset,
        batch_size: int,
        num_workers: int,
        output_dir: str,
        perplexity: float,
        n_iter: int,
        max_samples: int,
        dpi: int,
    ):
        self.eval_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_landmark,
            persistent_workers=num_workers > 0,
        )
        self.label_map = dataset._emotion_to_idx
        self.output_dir = output_dir
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.max_samples = max_samples
        self.dpi = dpi

    @torch.no_grad()
    def on_train_epoch_end(self, trainer, pl_module):
        pl_module.eval()
        all_embs = []
        all_labels = []
        device = pl_module.device

        for _, views, labels in self.eval_loader:
            x = views[0].to(device)
            feats = pl_module(x)["feats"]
            all_embs.append(feats.cpu())
            all_labels.append(labels)

        embeddings = torch.cat(all_embs, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()

        # Sample if too many points
        if len(embeddings) > self.max_samples:
            rng = np.random.default_rng(42 + trainer.current_epoch)
            idx = rng.choice(len(embeddings), size=self.max_samples, replace=False)
            embeddings = embeddings[idx]
            labels = labels[idx]

        # Run t-SNE
        coords = run_tsne(embeddings, self.perplexity, self.n_iter)

        # Save plot
        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, f"tsne_epoch_{trainer.current_epoch:03d}.png")
        title = f"t-SNE epoch {trainer.current_epoch:03d} — {len(embeddings)} clips"
        plot_tsne(coords, labels, self.label_map, title, output_path, self.dpi)

        # Compute clustering quality metrics
        cluster_quality = self._compute_cluster_quality(embeddings, labels)

        for metric_name, value in cluster_quality.items():
            pl_module.log(f"cluster/{metric_name}", value, on_epoch=True, sync_dist=True)

        print(f"\n[Epoch {trainer.current_epoch}] Cluster Quality:")
        for metric_name, value in cluster_quality.items():
            print(f"  {metric_name}: {value:.4f}")

        pl_module.train()

    def _compute_cluster_quality(self, embeddings, labels):
        from scipy.spatial.distance import cdist

        metrics = {}
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        unique_labels = np.unique(labels)
        centroids = {}
        for label in unique_labels:
            mask = labels == label
            centroids[label] = embeddings[mask].mean(axis=0)

        intra_dists = []
        for label in unique_labels:
            mask = labels == label
            class_embs = embeddings[mask]
            if len(class_embs) > 1:
                centroid = centroids[label]
                dists = np.linalg.norm(class_embs - centroid, axis=1)
                intra_dists.append(dists.mean())

        metrics['intra_class_dist'] = np.mean(intra_dists) if intra_dists else 0.0

        centroid_array = np.array([centroids[label] for label in unique_labels])
        if len(centroid_array) > 1:
            inter_dists = cdist(centroid_array, centroid_array, metric='euclidean')
            mask = np.triu(np.ones_like(inter_dists, dtype=bool), k=1)
            metrics['inter_class_dist'] = inter_dists[mask].mean()
        else:
            metrics['inter_class_dist'] = 0.0

        if metrics['intra_class_dist'] > 0:
            metrics['separation_ratio'] = metrics['inter_class_dist'] / metrics['intra_class_dist']
        else:
            metrics['separation_ratio'] = 0.0

        return metrics


# ---------------------------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="VideoSimCLR pretraining with landmarks and supervised contrastive learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    g = p.add_argument_group("Data")
    g.add_argument("--csv", default="crema_d_labeled_videos.csv")
    g.add_argument("--lmk_dir", default="landmarks/")
    g.add_argument("--num_frames", type=int, default=16)
    g.add_argument("--no_split", action="store_true",
                   help="Use full dataset for training (no train/val split; disables linear probe)")

    # Model
    g = p.add_argument_group("Model")
    g.add_argument("--loss_type", default="supcon",
                   choices=["supcon", "simclr", "simclr_hard"],
                   help="Loss function: supcon (uses labels, recommended), simclr, simclr_hard")
    g.add_argument("--feature_dim", type=int, default=512)
    g.add_argument("--lstm_hidden", type=int, default=384)
    g.add_argument("--temperature", type=float, default=0.07,
                   help="Contrastive temperature (0.07 recommended with balanced sampler)")

    # Optimization
    g = p.add_argument_group("Optimization")
    g.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "sgd", "lars"])
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--scheduler", default="warmup_cosine", choices=["warmup_cosine", "cosine", "none"])
    g.add_argument("--warmup_epochs", type=int, default=10)
    g.add_argument("--max_epochs", type=int, default=100)
    g.add_argument("--batch_size", type=int, default=48,
                   help="Batch size. With --balanced_sampler and --samples_per_class 8: use 48 (6×8)")
    g.add_argument("--num_workers", type=int, default=4)

    # Balanced sampling
    g = p.add_argument_group("Balanced Sampling")
    g.add_argument("--balanced_sampler", action="store_true",
                   help="Use EmotionBalancedSampler (guarantees K samples/class per batch)")
    g.add_argument("--samples_per_class", type=int, default=8,
                   help="Samples per emotion class per batch (used with --balanced_sampler)")

    # Hardware
    g = p.add_argument_group("Hardware")
    g.add_argument("--gpus", type=int, default=1)
    g.add_argument("--precision", default="32", choices=["32", "16-mixed", "bf16-mixed"])

    # Logging
    g = p.add_argument_group("Logging")
    g.add_argument("--output_dir", default="checkpoints")
    g.add_argument("--exp_name", default=None)
    g.add_argument("--wandb", action="store_true")
    g.add_argument("--wandb_project", default="emotion-ssl")
    g.add_argument("--seed", type=int, default=42)

    # t-SNE
    g = p.add_argument_group("t-SNE Plotting")
    g.add_argument("--save_tsne", action="store_true", help="Save t-SNE plot after each epoch")
    g.add_argument("--tsne_output_dir", default="plots/tsne")
    g.add_argument("--tsne_perplexity", type=float, default=30.0)
    g.add_argument("--tsne_n_iter", type=int, default=1000)
    g.add_argument("--tsne_max_samples", type=int, default=2000)
    g.add_argument("--tsne_dpi", type=int, default=150)

    # Linear probe
    g = p.add_argument_group("Linear Probe")
    g.add_argument("--probe_eval_every", type=int, default=10,
                   help="Run linear probe evaluation every N epochs (0 = disable)")
    g.add_argument("--probe_epochs", type=int, default=50,
                   help="Epochs to train the linear probe head")
    g.add_argument("--probe_lr", type=float, default=1e-2,
                   help="Learning rate for linear probe")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    pl.seed_everything(args.seed)
    torch.set_float32_matmul_precision("medium")

    exp_name = args.exp_name or f"{args.loss_type}-lstm"
    ckpt_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Augmentation transform for training views
    aug_transform = AugmentedLandmarkView(num_frames=args.num_frames)

    # Build training dataloader
    if args.no_split:
        # Full dataset, no linear probe
        loader, num_classes = build_landmark_dataloader(
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            split=None,
            num_frames=args.num_frames,
            transform=aug_transform,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_balanced_sampler=args.balanced_sampler,
            samples_per_class=args.samples_per_class,
        )
        probe_train_ds = None
        probe_val_ds = None
    else:
        # Speaker-stratified train/val split
        loader, num_classes = build_landmark_dataloader(
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            split="train",
            num_frames=args.num_frames,
            transform=aug_transform,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_balanced_sampler=args.balanced_sampler,
            samples_per_class=args.samples_per_class,
        )
        # Probe datasets: no augmentation, uniform subsampling only
        probe_train_ds = LandmarkDataset(
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            split="train",
            num_frames=args.num_frames,
            transform=None,
        )
        probe_val_ds = LandmarkDataset(
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            split="val",
            num_frames=args.num_frames,
            transform=None,
        )

    print(f"Dataset: {len(loader.dataset)} clips | {num_classes} emotion classes")
    print(f"Loss type: {args.loss_type.upper()}")
    if args.loss_type == "supcon":
        print("  → Will use emotion labels to form clusters (RECOMMENDED)")
    elif args.loss_type == "simclr_hard":
        print("  → Will use hard negative mining with emotion awareness")
    else:
        print("  → Standard instance discrimination (may not cluster by emotion)")
    if args.balanced_sampler:
        print(f"  → Class-balanced sampling: {args.samples_per_class} samples/class/batch")

    # Build model — input_dim reflects the filtered landmark set, not all 468
    model = create_video_ssl_model(
        method=args.loss_type,
        input_dim=INPUT_DIM,
        feature_dim=args.feature_dim,
        lstm_hidden=args.lstm_hidden,
        temperature=args.temperature,
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        scheduler_name=args.scheduler,
        max_epochs=args.max_epochs,
        num_frames=args.num_frames,
    )

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="{epoch:03d}-{train/loss:.4f}",
            save_top_k=3,
            monitor="train/loss_epoch",
            mode="min",
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # Linear probe (requires train/val split)
    if args.probe_eval_every > 0 and probe_train_ds is not None:
        callbacks.append(
            LinearProbeCallback(
                train_dataset=probe_train_ds,
                val_dataset=probe_val_ds,
                num_classes=num_classes,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                probe_epochs=args.probe_epochs,
                probe_lr=args.probe_lr,
                eval_every_n=args.probe_eval_every,
                save_dir=ckpt_dir,
            )
        )
    elif args.probe_eval_every > 0 and args.no_split:
        print("  ⚠️  Linear probe disabled: requires train/val split (remove --no_split)")

    # t-SNE plotting (uses no-aug dataset for clean visualization)
    if args.save_tsne:
        tsne_dataset = LandmarkDataset(
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            split="train" if not args.no_split else None,
            num_frames=args.num_frames,
            transform=None,
        )
        callbacks.append(
            TsnePlottingCallback(
                dataset=tsne_dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                output_dir=args.tsne_output_dir,
                perplexity=args.tsne_perplexity,
                n_iter=args.tsne_n_iter,
                max_samples=args.tsne_max_samples,
                dpi=args.tsne_dpi,
            )
        )

    # Logger
    logger = None
    if args.wandb:
        logger = WandbLogger(
            project=args.wandb_project,
            name=exp_name,
            save_dir=ckpt_dir,
        )

    # Trainer
    accelerator = "gpu" if args.gpus > 0 else "cpu"
    devices = args.gpus if args.gpus > 0 else 1

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision=args.precision if args.gpus > 0 else "32",
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
        gradient_clip_val=1.0,
    )

    print(f"\n{'='*80}")
    print(f"Starting {args.loss_type.upper()} pretraining")
    print(f"  Frames: {args.num_frames} | Batch: {args.batch_size} | Epochs: {args.max_epochs}")
    print(f"  Temperature: {args.temperature} | LR: {args.lr}")
    print(f"  Architecture: LSTM({args.lstm_hidden}) + Velocity → LayerNorm → Attention → Projection")
    if args.balanced_sampler:
        print(f"  Sampler: EmotionBalanced ({args.samples_per_class} samples/class)")
    print(f"{'='*80}\n")

    trainer.fit(model, train_dataloaders=loader)

    print(f"\n{'='*80}")
    print(f"Training complete!")
    print(f"  Checkpoints: {ckpt_dir}")
    if args.save_tsne:
        print(f"  t-SNE plots: {args.tsne_output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
