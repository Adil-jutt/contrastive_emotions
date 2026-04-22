"""
t-SNE visualization of video-level SSL embeddings.

Can operate in two modes:
  1. From a checkpoint: loads the model, runs inference, then plots.
  2. From a saved .pt file: loads pre-extracted embeddings and plots.

Usage examples
--------------
# Mode 1 – from checkpoint (extracts embeddings on the fly):
python emotion_recognition/plot_tsne.py \
    --ckpt checkpoints/simclr-resnet50/last.ckpt \
    --method simclr \
    --backbone resnet50 \
    --csv crema_d_labeled_videos.csv \
    --data_root . \
    --output plots/simclr_tsne.png

# Mode 2 – from saved embeddings file:
python emotion_recognition/plot_tsne.py \
    --embeddings_file embeddings/simclr_resnet50.pt \
    --output plots/simclr_tsne.png
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from sklearn.manifold import TSNE
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# Emotion-specific colour palette (CREMA-D has 6 classes)
EMOTION_COLORS = {
    "Angry":     "#E63946",
    "Disgusted": "#8338EC",
    "Fearful":   "#FB8500",
    "Happy":     "#2DC653",
    "Neutral":   "#4CC9F0",
    "Sad":       "#3A86FF",
}
DEFAULT_COLORS = [
    "#E63946", "#8338EC", "#FB8500",
    "#2DC653", "#4CC9F0", "#3A86FF",
    "#FF006E", "#FFBE0B", "#06D6A0",
]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="t-SNE plot of SSL video embeddings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Source: checkpoint (mode 1) OR pre-saved embeddings (mode 2)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", default=None,
                     help="Path to trained .ckpt file (extracts embeddings live)")
    src.add_argument("--embeddings_file", default=None,
                     help="Path to a pre-saved embeddings .pt file")

    # Needed only in checkpoint mode
    p.add_argument("--method", default="simclr",
                   choices=["simclr", "moco", "byol", "dino"])
    p.add_argument("--backbone", default="resnet50",
                   choices=["resnet18", "resnet50", "vit_tiny", "vit_small", "vit_base"])
    p.add_argument("--pool_mode", default="mean",
                   choices=["mean", "max", "attention"])
    p.add_argument("--csv", default="crema_d_labeled_videos.csv")
    p.add_argument("--data_root", default=".")
    p.add_argument("--path_col", default="full_path")
    p.add_argument("--label_col", default="emotion")
    p.add_argument("--num_frames", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--video_backend", default="auto",
                   choices=["auto", "decord", "cv2", "torchvision"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # ── Landmark mode ─────────────────────────────────────────────────────
    p.add_argument("--use_landmarks", action="store_true",
                   help="Use LandmarkDataset + LandmarkEncoder for embedding extraction.")
    p.add_argument("--lmk_dir", default="landmarks",
                   help="Directory with {stem}.lmk.npy files "
                        "(required when --use_landmarks).")
    p.add_argument("--hidden_dim", type=int, default=512,
                   help="LandmarkEncoder hidden dimension.")
    p.add_argument("--num_layers", type=int, default=4,
                   help="LandmarkEncoder Transformer layers.")
    p.add_argument("--num_heads", type=int, default=8,
                   help="LandmarkEncoder attention heads.")
    p.add_argument("--proj_hidden_dim", type=int, default=2048,
                   help="Projection network hidden dimension.")
    p.add_argument("--proj_output_dim", type=int, default=128,
                   help="Projection network output dimension.")
    p.add_argument("--pred_hidden_dim", type=int, default=4096,
                   help="Predictor network hidden dimension.")
    p.add_argument("--speaker_split_ratio", type=float, default=0.8,
                   help="Speaker-stratified split ratio for LandmarkDataset.")

    # t-SNE hyper-parameters
    p.add_argument("--perplexity", type=float, default=30.0,
                   help="t-SNE perplexity (try 15-50)")
    p.add_argument("--n_iter", type=int, default=1000,
                   help="t-SNE optimisation iterations")
    p.add_argument("--max_samples", type=int, default=5000,
                   help="Cap on number of points to plot (speeds up t-SNE)")

    # Output
    p.add_argument("--output", default="plots/tsne.png",
                   help="Path to save the plot (.png or .pdf)")
    p.add_argument("--title", default=None,
                   help="Plot title (auto-generated if not set)")
    p.add_argument("--dpi", type=int, default=150)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Embedding extraction (checkpoint mode)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_from_landmark_checkpoint(args):
    """Extract embeddings using the landmark pipeline."""
    from torch.utils.data import DataLoader
    from emotion_recognition.landmark_dataset import LandmarkDataset, collate_landmark
    from emotion_recognition.landmark_model import create_landmark_ssl_model

    dataset = LandmarkDataset(
        csv_path=args.csv,
        lmk_dir=args.lmk_dir,
        split="train",
        num_frames=args.num_frames,
        transform=None,
        speaker_split_ratio=args.speaker_split_ratio,
        seed=42,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_landmark,
        persistent_workers=args.num_workers > 0,
    )

    print(f"Loading landmark checkpoint: {args.ckpt}")
    model = create_landmark_ssl_model(
        method=args.method,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_frames=args.num_frames,
        proj_hidden_dim=args.proj_hidden_dim,
        proj_output_dim=args.proj_output_dim,
        pred_hidden_dim=args.pred_hidden_dim,
    )
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model.eval()
    model.to(args.device)
    print("Landmark checkpoint loaded.")

    all_embs, all_labels = [], []
    for _, views, labels in tqdm(loader, desc="Extracting landmark embeddings"):
        x = views[0].to(args.device)
        feats = model.encoder(x)
        all_embs.append(feats.cpu())
        all_labels.append(labels)

    embeddings = torch.cat(all_embs,   dim=0).numpy()
    labels     = torch.cat(all_labels, dim=0).numpy()
    label_map  = {name: i for i, name in enumerate(dataset.class_names)}

    return embeddings, labels, label_map


@torch.no_grad()
def extract_from_checkpoint(args):
    from torch.utils.data import DataLoader
    from emotion_recognition.dataset import VideoDataset, collate_video
    from emotion_recognition.models import create_video_ssl_model
    from emotion_recognition.transforms import VideoContrastiveTransform, ViewConfig

    _SIZE = {"resnet18": 112, "resnet50": 112,
             "vit_tiny": 224, "vit_small": 224, "vit_base": 224}
    img_size = _SIZE.get(args.backbone, 112)

    eval_cfg = ViewConfig(
        img_size=img_size,
        crop_scale=(0.875, 0.875),
        color_jitter_prob=0.0,
        grayscale_prob=0.0,
        gaussian_blur_prob=0.0,
        solarize_prob=0.0,
        horizontal_flip_prob=0.0,
    )
    transform = VideoContrastiveTransform([eval_cfg])

    dataset = VideoDataset(
        csv_path=args.csv,
        data_root=args.data_root,
        transform=transform,
        num_frames=args.num_frames,
        path_col=args.path_col,
        label_col=args.label_col or None,
        video_backend=args.video_backend,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_video,
        persistent_workers=args.num_workers > 0,
    )

    print(f"Loading checkpoint: {args.ckpt}")
    model = create_video_ssl_model(
        method=args.method,
        backbone=args.backbone,
        pool_mode=args.pool_mode,
    )
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(args.device)
    print("Checkpoint loaded.")

    all_embs, all_labels = [], []
    for _, views, labels in tqdm(loader, desc="Extracting embeddings"):
        x = views[0].to(args.device)
        feats = model.encoder(x)
        all_embs.append(feats.cpu())
        all_labels.append(labels)

    embeddings = torch.cat(all_embs,   dim=0).numpy()
    labels     = torch.cat(all_labels, dim=0).numpy()
    label_map  = dataset.label_map  # {name: int}

    return embeddings, labels, label_map


# ---------------------------------------------------------------------------
# Load from saved .pt file
# ---------------------------------------------------------------------------

def load_from_file(path: str):
    data = torch.load(path, map_location="cpu")
    embeddings = data["embeddings"].numpy()
    labels     = data["labels"].numpy()
    label_map  = data.get("label_map", {})
    return embeddings, labels, label_map


# ---------------------------------------------------------------------------
# t-SNE + plotting
# ---------------------------------------------------------------------------

def run_tsne(embeddings: np.ndarray, perplexity: float, n_iter: int) -> np.ndarray:
    print(f"Running t-SNE on {len(embeddings)} samples "
          f"(perplexity={perplexity}, n_iter={n_iter}) ...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=n_iter,
        random_state=42,
        init="pca",
        learning_rate="auto",
        n_jobs=-1,
    )
    return tsne.fit_transform(embeddings)


def plot_tsne(
    coords: np.ndarray,
    labels: np.ndarray,
    label_map: dict,
    title: str,
    output_path: str,
    dpi: int = 150,
):
    # Invert label_map: int -> name
    int_to_name = {v: k for k, v in label_map.items()} if label_map else {}
    unique_labels = sorted(set(labels.tolist()))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")

    legend_handles = []
    for i, lbl in enumerate(unique_labels):
        name  = int_to_name.get(lbl, str(lbl))
        color = EMOTION_COLORS.get(name, DEFAULT_COLORS[i % len(DEFAULT_COLORS)])
        mask  = labels == lbl
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, label=name,
            s=8, alpha=0.7, linewidths=0,
        )
        legend_handles.append(
            mpatches.Patch(color=color, label=f"{name}  (n={mask.sum()})")
        )

    ax.set_title(title, color="white", fontsize=14, pad=12)
    ax.set_xlabel("t-SNE dim 1", color="#aaaaaa", fontsize=10)
    ax.set_ylabel("t-SNE dim 2", color="#aaaaaa", fontsize=10)
    ax.tick_params(colors="#555555")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    legend = ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=9,
        framealpha=0.3,
        facecolor="#111122",
        edgecolor="#444466",
        labelcolor="white",
    )

    plt.tight_layout()
    os.makedirs(Path(output_path).parent, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ── Load or extract embeddings ────────────────────────────────────────
    if args.embeddings_file:
        print(f"Loading embeddings from: {args.embeddings_file}")
        embeddings, labels, label_map = load_from_file(args.embeddings_file)
        source_name = Path(args.embeddings_file).stem
    elif args.use_landmarks:
        embeddings, labels, label_map = extract_from_landmark_checkpoint(args)
        source_name = f"landmark-{args.method}"
    else:
        embeddings, labels, label_map = extract_from_checkpoint(args)
        source_name = f"{args.method}-{args.backbone}"

    print(f"Embeddings: {embeddings.shape}  |  classes: {len(set(labels.tolist()))}")

    # ── Subsample if needed ───────────────────────────────────────────────
    if len(embeddings) > args.max_samples:
        print(f"Subsampling to {args.max_samples} points for t-SNE ...")
        rng = np.random.default_rng(42)
        idx = rng.choice(len(embeddings), size=args.max_samples, replace=False)
        embeddings = embeddings[idx]
        labels     = labels[idx]

    # ── t-SNE ─────────────────────────────────────────────────────────────
    coords = run_tsne(embeddings, args.perplexity, args.n_iter)

    # ── Plot ──────────────────────────────────────────────────────────────
    title = args.title or f"t-SNE — {source_name} ({len(embeddings)} clips)"
    plot_tsne(coords, labels, label_map, title, args.output, args.dpi)


if __name__ == "__main__":
    main()
