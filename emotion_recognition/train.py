"""
Training script for VideoSimCLR with landmark sequences.

Usage:
  python train.py --csv crema_d_labeled_videos.csv --lmk_dir landmarks/ \\
    --num_frames 16 --method simclr --batch_size 8 --max_epochs 100 --save_tsne
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from emotion_recognition.landmark_dataset import LandmarkDataset, build_landmark_dataloader, collate_landmark
from emotion_recognition.models import create_video_ssl_model
from emotion_recognition.plot_tsne import run_tsne, plot_tsne


class TsnePlottingCallback(pl.Callback):
    """Save t-SNE plots after every training epoch."""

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

        if len(embeddings) > self.max_samples:
            rng = np.random.default_rng(42 + trainer.current_epoch)
            idx = rng.choice(len(embeddings), size=self.max_samples, replace=False)
            embeddings = embeddings[idx]
            labels = labels[idx]

        coords = run_tsne(embeddings, self.perplexity, self.n_iter)
        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, f"tsne_epoch_{trainer.current_epoch:03d}.png")
        title = f"t-SNE epoch {trainer.current_epoch:03d} — {len(embeddings)} clips"
        plot_tsne(coords, labels, self.label_map, title, output_path, self.dpi)
        pl_module.train()


def parse_args():
    p = argparse.ArgumentParser(
        description="VideoSimCLR pretraining with landmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    g = p.add_argument_group("Data")
    g.add_argument("--csv", default="crema_d_labeled_videos.csv")
    g.add_argument("--lmk_dir", default="landmarks/")
    g.add_argument("--num_frames", type=int, default=16)

    # Model
    g = p.add_argument_group("Model")
    g.add_argument("--method", default="simclr", choices=["simclr"])
    g.add_argument("--feature_dim", type=int, default=512)
    g.add_argument("--lstm_hidden", type=int, default=512)
    g.add_argument("--temperature", type=float, default=0.07, help="SimCLR temperature (lower=sharper, typical: 0.05-0.1)")

    # Optimization
    g = p.add_argument_group("Optimization")
    g.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "sgd", "lars"])
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--scheduler", default="warmup_cosine", choices=["warmup_cosine", "cosine", "none"])
    g.add_argument("--warmup_epochs", type=int, default=10)
    g.add_argument("--max_epochs", type=int, default=100)
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--num_workers", type=int, default=4)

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
    g.add_argument("--tsne_n_iter", type=int, default=500)
    g.add_argument("--tsne_max_samples", type=int, default=2000)
    g.add_argument("--tsne_dpi", type=int, default=150)

    return p.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed)
    torch.set_float32_matmul_precision("medium")

    exp_name = args.exp_name or f"{args.method}-lstm"
    ckpt_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Build dataloader
    loader, num_classes = build_landmark_dataloader(
        csv_path=args.csv,
        lmk_dir=args.lmk_dir,
        split=None,
        num_frames=args.num_frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Dataset: {len(loader.dataset)} clips | {num_classes} classes")

    # Build model
    model = create_video_ssl_model(
        method=args.method,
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
            monitor="train/loss",
            mode="min",
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    if args.save_tsne:
        eval_dataset = LandmarkDataset(
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            split=None,
            num_frames=args.num_frames,
        )
        callbacks.append(
            TsnePlottingCallback(
                dataset=eval_dataset,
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
    )

    print(f"\nStarting {args.method.upper()} pretraining ({args.num_frames} frames, {args.batch_size} batch)\n")
    trainer.fit(model, train_dataloaders=loader)
    print(f"\nTraining complete. Checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    main()
