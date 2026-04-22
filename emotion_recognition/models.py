"""
Deep VideoSimCLR model with LSTM backbone for temporal dynamics in landmark sequences.
Fully standalone implementation with custom SimCLR loss and optimizers.

Architecture:
  1. Input projection with BatchNorm (1404D → feature_dim)
  2. Positional encoding
  3. Deep temporal convolution (4 blocks, multi-scale kernels)
  4. Bidirectional LSTM backbone (5 layers for deep temporal modeling)
  5. Stacked multi-layer temporal attention (2 layers)
  6. Adaptive temporal pooling with gating
  7. Very deep projection head (5 dense blocks with residual shortcuts)

Components:
  - TemporalConv: 4 residual conv blocks with layer normalization
  - LSTM: 5-layer bidirectional LSTM for temporal sequence modeling
  - TemporalAttention: 2-layer stacked multi-head attention with FFN
  - DeepProjectionHead: 5-block projection with 1536→256D with residual shortcuts

Loss: SimCLR NT-Xent (Normalized Temperature-scaled Cross Entropy) contrastive loss
Optimizers: SGD, Adam, AdamW, LARS
Schedulers: Warmup Cosine Annealing, Cosine Annealing, None
"""

from typing import Dict

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

def simclr_loss_func(z: torch.Tensor, temperature: float = 0.07, **kwargs):
    """
    SimCLR NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.
    
    Args:
        z: Normalized embeddings of shape (2B, D) where first B are from view1 and B from view2
        temperature: Temperature parameter for scaling (lower = sharper)
    
    Returns:
        Scalar loss value
    """
    batch_size = z.shape[0] // 2
    z = F.normalize(z, dim=1)  # L2 normalize embeddings
    
    # Compute pairwise cosine similarity: (2B, 2B)
    sim_matrix = torch.matmul(z, z.T) / temperature
    
    # Create positive pair indices
    # Samples 0..B are from view1, B..2B are from view2
    # Positive pairs: (i, B+i) and (B+i, i)
    labels = torch.arange(batch_size, device=z.device)
    labels = torch.cat([labels + batch_size, labels])
    
    # Remove self-similarity from logits (set diagonal to very negative)
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))
    
    # Compute cross entropy: correct label is the positive pair index
    loss = F.cross_entropy(sim_matrix, labels)
    return loss


# ---------------------------------------------------------------------------
# Optimizer Helpers
# ---------------------------------------------------------------------------

class LARS(torch.optim.Optimizer):
    """Layer-wise Adaptive Rate Scaling (LARS) optimizer."""
    
    def __init__(self, params, lr=1.0, weight_decay=1e-4, eta=1e-3, **kwargs):
        defaults = dict(lr=lr, weight_decay=weight_decay, eta=eta)
        super().__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
                loss.backward()
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                d_p = p.grad.data
                p_norm = torch.norm(p.data)
                g_norm = torch.norm(d_p)
                
                if p_norm > 0 and g_norm > 0:
                    adaptive_lr = group['eta'] * p_norm / (g_norm + group['weight_decay'] * p_norm)
                    adaptive_lr = min(adaptive_lr, group['lr'])
                else:
                    adaptive_lr = group['lr']
                
                if group['weight_decay'] != 0:
                    d_p.add_(p.data, alpha=group['weight_decay'])
                
                p.data.add_(d_p, alpha=-adaptive_lr)
        
        return loss


class LinearWarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    """Linear warmup followed by cosine annealing."""
    
    def __init__(self, optimizer, warmup_epochs, max_epochs, warmup_start_lr=0.0, 
                 eta_min=0.0, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * 
                self.last_epoch / self.warmup_epochs
                for base_lr in self.base_lrs
            ]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
            return [
                self.eta_min + (base_lr - self.eta_min) * 0.5 * (1 + torch.cos(torch.tensor(torch.pi * progress)))
                for base_lr in self.base_lrs
            ]


# ---------------------------------------------------------------------------
# Temporal Components
# ---------------------------------------------------------------------------

class TemporalConv(nn.Module):
    """Deep 1D temporal convolution blocks with residual connections."""

    def __init__(self, dim, num_blocks=4):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(dim),
                nn.ReLU(),
                nn.Conv1d(dim, dim, kernel_size=5, padding=2),
                nn.BatchNorm1d(dim),
                nn.ReLU(),
            )
            for _ in range(num_blocks)
        ])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_blocks)])

    def forward(self, x):
        # x: (B, T, D)
        for block, norm in zip(self.blocks, self.layer_norms):
            residual = x
            x = x.transpose(1, 2)  # (B, D, T)
            x = block(x)
            x = x.transpose(1, 2)  # (B, T, D)
            x = norm(x + residual)
        return x


class TemporalAttention(nn.Module):
    """Multi-head self-attention with FFN, stacked attention blocks."""

    def __init__(self, dim, heads=8, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': nn.MultiheadAttention(
                    embed_dim=dim, num_heads=heads, batch_first=True, dropout=0.1
                ),
                'norm1': nn.LayerNorm(dim),
                'ff': nn.Sequential(
                    nn.Linear(dim, dim * 4),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(dim * 4, dim),
                ),
                'norm2': nn.LayerNorm(dim),
            })
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer_dict in self.layers:
            attn_out, _ = layer_dict['attn'](x, x, x)
            x = layer_dict['norm1'](x + attn_out)
            ff_out = layer_dict['ff'](x)
            x = layer_dict['norm2'](x + ff_out)
        return x


class DeepProjectionHead(nn.Module):
    """Very deep projection head with multiple residual shortcuts and dense layers."""

    def __init__(self, input_dim, proj_dim=128):
        super().__init__()
        # Expand to larger dimension first
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, 1536),
            nn.BatchNorm1d(1536),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        self.block2 = nn.Sequential(
            nn.Linear(1536, 1536),
            nn.BatchNorm1d(1536),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        self.block3 = nn.Sequential(
            nn.Linear(1536, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        self.block4 = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        self.block5 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        # Final projection
        self.final = nn.Linear(256, proj_dim)
        
        # Shortcuts for residual connections
        self.shortcut1 = nn.Linear(input_dim, 1536)
        self.shortcut3 = nn.Linear(1536, 1024)  # After block3
        self.shortcut4 = nn.Linear(1024, 512)   # After block4

    def forward(self, x):
        # Block 1 with shortcut
        out = self.block1(x)
        out = out + self.shortcut1(x)
        
        # Block 2 with internal skip
        out2 = self.block2(out)
        out = out + out2
        
        # Block 3 with shortcut
        out = self.block3(out)
        out = out + self.shortcut3(out2)  # Shortcut from block2 output
        
        # Block 4 with shortcut
        out4 = self.block4(out)
        out = out4 + self.shortcut4(out)
        
        # Block 5
        out = self.block5(out)
        
        # Final projection
        out = self.final(out)
        return out


# ---------------------------------------------------------------------------
# Core Model
# ---------------------------------------------------------------------------

class CustomVideoSimCLR(nn.Module):
    """Landmark → Embedding encoder using deep LSTM backbone with attention."""

    def __init__(self, input_dim=1404, feature_dim=512, lstm_hidden=512, num_frames=16):
        super().__init__()
        
        # Input projection layer - adapt to input size
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Positional encoding
        self.pos_enc = nn.Parameter(torch.zeros(1, num_frames, feature_dim))
        nn.init.trunc_normal_(self.pos_enc, std=0.02)

        # Deep temporal convolution (4 blocks for increased depth)
        self.temporal_conv = TemporalConv(feature_dim, num_blocks=4)

        # Deeper LSTM backbone - 5 layers bidirectional
        self.lstm = nn.LSTM(
            feature_dim,
            lstm_hidden,
            num_layers=5,  # Increased from 3 to 5
            batch_first=True,
            dropout=0.4,  # Higher dropout for regularization
            bidirectional=True,
        )

        # Stacked temporal attention (2 layers)
        self.attention = TemporalAttention(lstm_hidden * 2, num_layers=2)

        # Adaptive pooling to aggregate temporal information
        lstm_output_dim = lstm_hidden * 2
        self.pool = nn.Sequential(
            nn.Linear(lstm_output_dim, lstm_hidden),
            nn.BatchNorm1d(lstm_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(lstm_hidden, lstm_hidden),
            nn.Tanh(),
        )

        # Deep projection head
        self.projector = DeepProjectionHead(lstm_hidden, 128)

    def forward(self, x):
        # x: (B, T, D) where D=input_dim, T=num_frames
        B, T, D = x.shape
        
        # Project input landmarks to feature space
        feats = self.input_proj(x.view(B * T, D)).view(B, T, -1)
        
        # Add positional encoding
        feats = feats + self.pos_enc
        
        # Deep temporal convolution for temporal dynamics
        feats = self.temporal_conv(feats)
        
        # LSTM backbone for sequential modeling
        lstm_out, _ = self.lstm(feats)
        
        # Multi-layer temporal attention
        attn_out = self.attention(lstm_out)
        
        # Adaptive pooling with learned gate
        pooled = torch.mean(attn_out, dim=1)  # Mean pooling across time
        pooled = self.pool(pooled)
        
        # Deep projection for contrastive learning
        z = self.projector(pooled)
        z = F.normalize(z, dim=1)

        return pooled, z


# ---------------------------------------------------------------------------
# Optimizer & Scheduler Helpers
# ---------------------------------------------------------------------------

def _build_optimizer(params, name: str, lr: float, wd: float) -> torch.optim.Optimizer:
    opts = {
        "sgd": lambda: torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=0.9),
        "adam": lambda: torch.optim.Adam(params, lr=lr, weight_decay=wd),
        "adamw": lambda: torch.optim.AdamW(params, lr=lr, weight_decay=wd),
        "lars": lambda: LARS(params, lr=lr, weight_decay=wd, eta=1e-3),
    }
    if name not in opts:
        raise ValueError(f"Unknown optimizer '{name}'. Choose from {list(opts)}")
    return opts[name]()


def _build_scheduler(opt, name: str, max_epochs: int, warmup_epochs: int):
    if name == "warmup_cosine":
        return LinearWarmupCosineAnnealingLR(
            opt,
            warmup_epochs=warmup_epochs,
            max_epochs=max_epochs,
            warmup_start_lr=1e-6,
            eta_min=1e-6,
        )
    elif name == "cosine":
        return CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)
    elif name == "none":
        return None
    raise ValueError(f"Unknown scheduler '{name}'.")


# ---------------------------------------------------------------------------
# Lightning Module
# ---------------------------------------------------------------------------

class VideoSimCLR(pl.LightningModule):
    """SimCLR for landmark-based emotion recognition."""

    def __init__(
        self,
        feature_dim: int = 512,
        lstm_hidden: int = 512,
        temperature: float = 0.07,
        optimizer_name: str = "adamw",
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        max_epochs: int = 100,
        warmup_epochs: int = 10,
        scheduler_name: str = "warmup_cosine",
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone", "pool_mode"])

        num_frames = kwargs.get("num_frames", 16)
        self.model = CustomVideoSimCLR(
            input_dim=1404,
            feature_dim=feature_dim,
            lstm_hidden=lstm_hidden,
            num_frames=num_frames,
        )

    def forward(self, x: torch.Tensor) -> Dict:
        pooled, z = self.model(x)
        return {"feats": pooled, "z": z}

    def training_step(self, batch, batch_idx):
        indexes, views, _ = batch
        z = torch.cat([self(v)["z"] for v in views], dim=0)
        loss = simclr_loss_func(z, temperature=self.hparams.temperature)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        opt = _build_optimizer(
            self.parameters(),
            self.hparams.optimizer_name,
            self.hparams.lr,
            self.hparams.weight_decay,
        )
        sched = _build_scheduler(
            opt,
            self.hparams.scheduler_name,
            self.hparams.max_epochs,
            self.hparams.warmup_epochs,
        )
        if sched is None:
            return opt
        return [opt], [{"scheduler": sched, "interval": "epoch"}]


def create_video_ssl_model(method: str = "simclr", max_epochs: int = 100, **kwargs):
    """Factory for creating SSL models (currently only SimCLR)."""
    if method != "simclr":
        raise ValueError(f"Only 'simclr' is supported. Got: {method}")
    return VideoSimCLR(max_epochs=max_epochs, **kwargs)
