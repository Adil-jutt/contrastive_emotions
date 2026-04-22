# VideoSimCLR + Landmark Dataset - Clean Project

A focused, minimal implementation of **VideoSimCLR** for self-supervised emotion recognition using facial landmarks.

## Project Structure

```
action_test_clean/
├── emotion_recognition/
│   ├── __init__.py              # Package marker
│   ├── models.py                # VideoSimCLR + CustomVideoSimCLR (LSTM-based)
│   ├── landmark_dataset.py      # LandmarkDataset + DataLoader builder
│   ├── train.py                 # Training script with t-SNE plotting
│   └── plot_tsne.py             # t-SNE visualization utility
├── crema_d_labeled_videos.csv   # Dataset CSV (symlink)
├── landmarks/                   # Pre-extracted landmark .npy files (symlink)
├── solo-learn/                  # Solo-learn library for loss functions (symlink)
├── checkpoints/                 # Saved checkpoints (created at runtime)
└── plots/tsne/                  # t-SNE plots (created at runtime)
```

## Components

### Model: VideoSimCLR
- **Input**: (B, T, 1404) landmark sequences (T frames, 468 landmarks × 3 coords)
- **Processing**:
  1. Linear projection → feature_dim
  2. Positional encoding
  3. Temporal 1D convolution
  4. Bidirectional LSTM (3 layers)
  5. Multi-head attention
  6. Mean pooling
  7. Deep projection head
- **Loss**: SimCLR NT-Xent contrastive loss
- **Output**: (B, D) embeddings + (B, 128) normalized projections

### Dataset: LandmarkDataset
- Loads pre-extracted `.lmk.npy` files
- Provides two views per sample for contrastive learning
- Speaker-stratified train/val split support

## Usage

### Basic 1-epoch training
```bash
cd /home/adil/Downloads/action_test_clean
python emotion_recognition/train.py \
  --csv crema_d_labeled_videos.csv \
  --lmk_dir landmarks/ \
  --batch_size 8 \
  --max_epochs 1
```

### 100-epoch training with t-SNE plots
```bash
python emotion_recognition/train.py \
  --csv crema_d_labeled_videos.csv \
  --lmk_dir landmarks/ \
  --batch_size 8 \
  --max_epochs 100 \
  --save_tsne \
  --tsne_output_dir plots/tsne
```

### Custom parameters
```bash
python emotion_recognition/train.py \
  --csv crema_d_labeled_videos.csv \
  --lmk_dir landmarks/ \
  --feature_dim 512 \
  --lstm_hidden 256 \
  --num_frames 16 \
  --batch_size 32 \
  --lr 1e-3 \
  --max_epochs 50 \
  --gpus 1 \
  --precision 16-mixed
```

## Training Arguments

### Data
- `--csv`: Path to dataset CSV (default: `crema_d_labeled_videos.csv`)
- `--lmk_dir`: Directory with landmark .npy files (default: `landmarks/`)
- `--num_frames`: Number of frames per sequence (default: 16)

### Model
- `--feature_dim`: Hidden dimension (default: 512)
- `--lstm_hidden`: LSTM hidden size (default: 512)
- `--temperature`: SimCLR temperature (default: 0.2)

### Optimization
- `--optimizer`: One of `adamw`, `adam`, `sgd`, `lars` (default: `adamw`)
- `--lr`: Learning rate (default: 3e-4)
- `--weight_decay`: Weight decay (default: 1e-4)
- `--scheduler`: One of `warmup_cosine`, `cosine`, `none` (default: `warmup_cosine`)
- `--warmup_epochs`: Warmup steps (default: 10)
- `--max_epochs`: Total epochs (default: 100)
- `--batch_size`: Batch size (default: 32)

### Hardware
- `--gpus`: Number of GPUs (default: 1, set 0 for CPU)
- `--precision`: `32`, `16-mixed`, or `bf16-mixed` (default: `32`)

### t-SNE Plotting
- `--save_tsne`: Enable t-SNE plots after each epoch
- `--tsne_output_dir`: Output directory (default: `plots/tsne`)
- `--tsne_perplexity`: t-SNE perplexity (default: 30.0)
- `--tsne_n_iter`: t-SNE iterations (default: 500)
- `--tsne_max_samples`: Max samples for t-SNE (default: 2000)

## Output

Checkpoints are saved to:
```
checkpoints/simclr-lstm/
├── epoch_000-train_loss.ckpt
├── epoch_001-train_loss.ckpt
└── last.ckpt
```

t-SNE plots (if enabled) are saved to:
```
plots/tsne/
├── tsne_epoch_000.png
├── tsne_epoch_001.png
└── ...
```

## Key Differences from Original

- **Only VideoSimCLR**: Removed VideoMoCo, VideoBYOL, VideoDINO
- **Landmark-only**: No video frame backbone
- **LSTM-based**: Custom temporal processing with attention
- **Minimal code**: ~200 lines for models, ~150 for dataset, ~250 for training
- **Clean imports**: Only imports what's needed

## Requirements

All dependencies are inherited from the original `action_test`:
- PyTorch Lightning
- scikit-learn (for t-SNE)
- matplotlib (for plotting)

## Running a Quick Test

```bash
cd /home/adil/Downloads/action_test_clean
python -m pytest emotion_recognition/models.py::VideoSimCLR -v 2>/dev/null || \
python -c "import torch; from emotion_recognition.models import VideoSimCLR; \
  m = VideoSimCLR(); x = torch.randn(2,16,1404); o = m(x); \
  print(f'✓ Model OK: z={o[\"z\"].shape}, feats={o[\"feats\"].shape}')"
```

---

**Note**: Data files (CSV, landmarks, solo-learn) are symlinked to the original directory to save space.
