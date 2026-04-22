# ✓ Clean Project Setup Complete

Your new clean project folder is ready at:
```
/home/adil/Downloads/action_test_clean/
```

## 📁 What's Inside

### Core Model Files (emotion_recognition/)
- **models.py** (350 lines)
  - `TemporalConv`: 1D convolution for temporal feature extraction
  - `TemporalAttention`: Multi-head self-attention + FFN
  - `DeepProjectionHead`: Deep projection with residual shortcuts
  - `CustomVideoSimCLR`: LSTM-based landmark encoder
  - `VideoSimCLR`: PyTorch Lightning wrapper with SimCLR loss

- **landmark_dataset.py** (180 lines)
  - `LandmarkDataset`: Load .lmk.npy files, return landmark pairs
  - `collate_landmark`: Batch collation function
  - `build_landmark_dataloader`: DataLoader factory

- **train.py** (280 lines)
  - `TsnePlottingCallback`: Save t-SNE plots after each epoch
  - `parse_args()`: CLI argument parsing
  - `main()`: Training loop with PyTorch Lightning

- **plot_tsne.py** (copied from original)
  - t-SNE visualization utilities

### Project Files
- **verify.py**: Quick test script (model, dataset, loss)
- **README.md**: Complete documentation
- **Symlinks to data**:
  - `crema_d_labeled_videos.csv` → original CSV
  - `landmarks/` → landmark files (~1GB)
  - `solo-learn/` → loss functions + utilities

## 🚀 Quick Start

### 1. Verify Setup
```bash
cd /home/adil/Downloads/action_test_clean
python verify.py
```

### 2. Run Training (1 epoch)
```bash
python emotion_recognition/train.py \
  --max_epochs 1 \
  --batch_size 8
```

### 3. Run Full Training (100 epochs with t-SNE)
```bash
python emotion_recognition/train.py \
  --max_epochs 100 \
  --batch_size 32 \
  --save_tsne \
  --lr 3e-4
```

## 📊 Key Differences from Original

| Aspect | Original | Clean |
|--------|----------|-------|
| Models | 4 (SimCLR, MoCo, BYOL, DINO) | 1 (SimCLR only) |
| Backbones | ResNet, ViT | None (LSTM-based) |
| Lines of code (models) | 700+ | 350 |
| Structure | Complex with multiple paths | Single, focused path |
| Dependencies | Full solo-learn replicas | Symlinked |
| File size | ~5MB code | ~50KB code |

## 📝 File Structure

```
action_test_clean/
├── emotion_recognition/
│   ├── __init__.py           (empty package marker)
│   ├── models.py             (VideoSimCLR implementation)
│   ├── landmark_dataset.py   (Data loading)
│   ├── train.py              (Training script + t-SNE callback)
│   └── plot_tsne.py          (Visualization utility)
├── verify.py                 (Verification script)
├── README.md                 (Full documentation)
├── crema_d_labeled_videos.csv (symlink → original)
├── landmarks/                (symlink → original)
└── solo-learn/               (symlink → original)

# Created at runtime:
├── checkpoints/              (saved models)
└── plots/tsne/              (t-SNE plots per epoch)
```

## 🔧 Model Architecture

```
Input: (B, T, 1404)  [T frames, 468 landmarks × 3 coords]
    ↓
Linear Projection → (B, T, feature_dim=512)
    ↓
+ Positional Encoding
    ↓
Temporal Conv 1D
    ↓
Bidirectional LSTM (3 layers) → (B, T, 1024)
    ↓
Multi-head Attention
    ↓
Mean Pooling → (B, 1024)
    ↓
Tanh Pooling → (B, 512)
    ↓
Deep Projection Head → (B, 128) [normalized]
    ↓
SimCLR Loss (NT-Xent)
```

## 🧪 Testing Commands

```bash
# Test model
python -c "from emotion_recognition.models import VideoSimCLR; \
import torch; m = VideoSimCLR(); x = torch.randn(2,16,1404); \
print('Model OK:', m(x)['z'].shape)"

# Test dataset
python -c "from emotion_recognition.landmark_dataset import LandmarkDataset; \
ds = LandmarkDataset('crema_d_labeled_videos.csv', 'landmarks/'); \
print('Dataset OK:', len(ds), 'samples')"

# Run verification
python verify.py
```

## 📈 Expected Training

For 100 epochs with default settings:
- Batch size: 32
- Learning rate: 3e-4 (with warmup)
- Loss should decrease monotonically
- t-SNE plots show improving cluster separation

## 💾 Checkpoints

```
checkpoints/simclr-lstm/
├── epoch_000-loss.ckpt  (top-1 by loss)
├── epoch_001-loss.ckpt  (top-2 by loss)
├── epoch_002-loss.ckpt  (top-3 by loss)
└── last.ckpt            (latest)
```

## ✨ No More Confusion!

✓ Only VideoSimCLR (not 4 different models)
✓ Only landmark input (not video frames)
✓ Only essential code (~850 lines total)
✓ Clear, focused project structure
✓ Complete documentation

---

**Ready to train!** Start with:
```bash
cd /home/adil/Downloads/action_test_clean
python emotion_recognition/train.py --max_epochs 100 --save_tsne
```
