"""
Deep VideoSimCLR model with LSTM backbone for temporal dynamics in landmark sequences.
NOW WITH SUPERVISED CONTRASTIVE LEARNING for proper emotion clustering.

Key Changes:
  1. Added SupCon loss that uses emotion labels to form clusters
  2. Simplified architecture to prevent overfitting to instance identity
  3. Added emotion-aware hard negative mining
  4. Better regularization and attention mechanisms

Architecture:
  1. Input projection with BatchNorm (1404D → feature_dim)
  2. Positional encoding
  3. Temporal convolution (2 blocks, simplified)
  4. Bidirectional LSTM backbone (3 layers - reduced from 5)
  5. Attention pooling
  6. Projection head (3 layers with residual - reduced from 5)

Loss Options:
  - supcon: Supervised Contrastive Learning (uses emotion labels)
  - simclr: Standard SimCLR (instance discrimination)
  - simclr_hard: SimCLR with emotion-aware hard negative mining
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

def supcon_loss_func(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07):
    """
    Supervised Contrastive Learning loss.
    Pulls together samples with the same emotion label.
    
    Args:
        z: Normalized embeddings of shape (2B, D) where first B are from view1 and B from view2
        labels: Emotion labels of shape (B,) - will be duplicated for both views
        temperature: Temperature parameter for scaling
    
    Returns:
        Scalar loss value
    """
    batch_size = z.shape[0] // 2
    z = F.normalize(z, dim=1)
    
    # Duplicate labels for both views
    labels = torch.cat([labels, labels], dim=0)
    
    # Compute pairwise cosine similarity: (2B, 2B)
    sim_matrix = torch.matmul(z, z.T) / temperature

    # Create mask for positive pairs (same emotion label, different instance)
    label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    label_mask.fill_diagonal_(False)  # Exclude self-comparison

    # Remove self-similarity from logits
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))

    # Numerically stable log probabilities via logsumexp
    log_prob = sim_matrix - torch.logsumexp(sim_matrix, dim=1, keepdim=True)

    # Average log probability over positive pairs.
    # IMPORTANT: use masked_fill(~label_mask, 0) NOT multiplication by label_mask.
    # Diagonal entries have log_prob = -inf; multiplying by 0 (False) gives NaN.
    # masked_fill avoids this by replacing non-positive positions with 0 before summing.
    pos_per_sample = label_mask.sum(dim=1)
    loss = -(log_prob.masked_fill(~label_mask, 0.0)).sum(dim=1) / pos_per_sample.clamp(min=1)
    
    return loss.mean()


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
    z = F.normalize(z, dim=1)
    
    # Compute pairwise cosine similarity: (2B, 2B)
    sim_matrix = torch.matmul(z, z.T) / temperature
    
    # Create positive pair indices
    labels = torch.arange(batch_size, device=z.device)
    labels = torch.cat([labels + batch_size, labels])
    
    # Remove self-similarity from logits
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))
    
    # Compute cross entropy
    loss = F.cross_entropy(sim_matrix, labels)
    return loss


def simclr_loss_with_hard_negatives(z: torch.Tensor, labels: torch.Tensor, 
                                     temperature: float = 0.07):
    """
    SimCLR with emotion-aware hard negative mining.
    Upweights negatives that have the same emotion label (harder to distinguish).
    
    Args:
        z: Normalized embeddings of shape (2B, D)
        labels: Emotion labels of shape (B,)
        temperature: Temperature parameter
    
    Returns:
        Scalar loss value
    """
    batch_size = z.shape[0] // 2
    z = F.normalize(z, dim=1)
    
    # Duplicate labels for both views
    labels = torch.cat([labels, labels], dim=0)
    
    # Compute similarity matrix
    sim_matrix = torch.matmul(z, z.T) / temperature
    
    # Standard positive pairs (augmentations of same instance)
    pos_labels = torch.arange(batch_size, device=z.device)
    pos_labels = torch.cat([pos_labels + batch_size, pos_labels])
    
    # Identify hard negatives (same emotion, different instance)
    label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    identity_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    hard_neg_mask = label_mask & ~identity_mask
    
    # Upweight hard negatives
    weights = torch.ones_like(sim_matrix)
    weights[hard_neg_mask] = 2.0  # Hard negatives weighted 2x
    
    # Remove self-similarity
    sim_matrix = sim_matrix.masked_fill(identity_mask, float('-inf'))
    
    # Weighted cross entropy
    weighted_sim = sim_matrix * weights
    loss = F.cross_entropy(weighted_sim, pos_labels)
    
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
# Temporal Components (Simplified)
# ---------------------------------------------------------------------------

class TemporalConv(nn.Module):
    """Simplified 1D temporal convolution blocks with residual connections."""

    def __init__(self, dim, num_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Conv1d(dim, dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(dim),
            )
            for _ in range(num_blocks)
        ])
        self.activations = nn.ModuleList([nn.ReLU() for _ in range(num_blocks)])

    def forward(self, x):
        # x: (B, T, D)
        for block, activation in zip(self.blocks, self.activations):
            residual = x
            x = x.transpose(1, 2)  # (B, D, T)
            x = block(x)
            x = x.transpose(1, 2)  # (B, T, D)
            x = activation(x + residual)
        return x


class AttentionPooling(nn.Module):
    """Learned attention-based pooling over temporal dimension."""
    
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1)
        )
    
    def forward(self, x):
        # x: (B, T, D)
        attn_weights = torch.softmax(self.attention(x), dim=1)  # (B, T, 1)
        pooled = (x * attn_weights).sum(dim=1)  # (B, D)
        return pooled


class ProjectionHead(nn.Module):
    """Simplified projection head with residual connection."""

    def __init__(self, input_dim, hidden_dim=512, proj_dim=128):
        super().__init__()
        
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        self.block3 = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
        )
        
        # Shortcut for residual
        self.shortcut = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()

    def forward(self, x):
        # Block 1
        out = self.block1(x)
        out = out + self.shortcut(x)
        
        # Block 2 with residual
        out = self.block2(out) + out
        
        # Final projection
        out = self.block3(out)
        return out


# ---------------------------------------------------------------------------
# Core Model (Simplified)
# ---------------------------------------------------------------------------

class CustomVideoSimCLR(nn.Module):
    """
    Landmark → Embedding encoder using LSTM with attention.

    Architecture:
      Position projection (1404→feature_dim) + Velocity projection (1404→feature_dim)
      → sum → Positional encoding → TemporalConv → BiLSTM → LayerNorm
      → AttentionPooling → ProjectionHead → L2-normalized embedding

    Velocity branch captures facial dynamics (emotion is in movement, not just position).
    LayerNorm after LSTM prevents hidden-state magnitude explosion across 3 layers.
    """

    def __init__(self, input_dim=1404, feature_dim=512, lstm_hidden=384, num_frames=16):
        super().__init__()

        # Position projection branch
        self.pos_proj = nn.Linear(input_dim, feature_dim)

        # Velocity projection branch (frame-to-frame differences)
        self.vel_proj = nn.Linear(input_dim, feature_dim)

        # Shared BN + activation after combining position + velocity
        self.input_bn = nn.BatchNorm1d(feature_dim)
        self.input_drop = nn.Dropout(0.2)

        # Positional encoding
        self.pos_enc = nn.Parameter(torch.zeros(1, num_frames, feature_dim))
        nn.init.trunc_normal_(self.pos_enc, std=0.02)

        # Temporal convolution (2 blocks)
        self.temporal_conv = TemporalConv(feature_dim, num_blocks=2)

        # LSTM backbone (3 layers, bidirectional)
        self.lstm = nn.LSTM(
            feature_dim,
            lstm_hidden,
            num_layers=3,
            batch_first=True,
            dropout=0.3,
            bidirectional=True,
        )

        # LayerNorm after LSTM — prevents hidden-state magnitude drift across layers
        lstm_output_dim = lstm_hidden * 2
        self.lstm_norm = nn.LayerNorm(lstm_output_dim)

        # Attention pooling
        self.attention_pool = AttentionPooling(lstm_output_dim)

        # Projection head
        self.projector = ProjectionHead(lstm_output_dim, hidden_dim=512, proj_dim=128)

    def forward(self, x):
        # x: (B, T, D) where D=input_dim, T=num_frames
        B, T, D = x.shape

        # Sanitize input — landmark .npy files can contain NaN from extraction failures
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

        # Compute frame-to-frame velocity (zero-padded for first frame)
        velocity = torch.zeros_like(x)
        velocity[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]   # (B, T, D)

        # Project position and velocity separately, then combine
        pos_feats = self.pos_proj(x.view(B * T, D))         # (B*T, feature_dim)
        vel_feats = self.vel_proj(velocity.view(B * T, D))   # (B*T, feature_dim)
        feats = F.relu(self.input_drop(self.input_bn(pos_feats + vel_feats)))
        feats = feats.view(B, T, -1)                         # (B, T, feature_dim)

        # Add positional encoding
        feats = feats + self.pos_enc

        # Temporal convolution
        feats = self.temporal_conv(feats)

        # LSTM for sequential modeling
        lstm_out, _ = self.lstm(feats)                       # (B, T, lstm_hidden*2)

        # LayerNorm over hidden dimension
        lstm_out = self.lstm_norm(lstm_out)

        # Attention-based pooling
        pooled = self.attention_pool(lstm_out)               # (B, lstm_hidden*2)

        # Projection for contrastive learning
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
    """SimCLR/SupCon for landmark-based emotion recognition."""

    def __init__(
        self,
        feature_dim: int = 512,
        lstm_hidden: int = 384,
        temperature: float = 0.05,
        loss_type: str = "supcon",  # NEW: supcon, simclr, simclr_hard
        optimizer_name: str = "adamw",
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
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
        
        # Select loss function
        self.loss_func = {
            "supcon": supcon_loss_func,
            "simclr": simclr_loss_func,
            "simclr_hard": simclr_loss_with_hard_negatives,
        }[loss_type]

    def forward(self, x: torch.Tensor) -> Dict:
        pooled, z = self.model(x)
        return {"feats": pooled, "z": z}

    def training_step(self, batch, batch_idx):
        indexes, views, labels = batch
        
        # Get embeddings for both views
        z = torch.cat([self(v)["z"] for v in views], dim=0)
        
        # Compute loss (supcon uses labels, simclr ignores them)
        if self.hparams.loss_type == "supcon" or self.hparams.loss_type == "simclr_hard":
            loss = self.loss_func(z, labels, temperature=self.hparams.temperature)
        else:
            loss = self.loss_func(z, temperature=self.hparams.temperature)
        
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train/temperature", self.hparams.temperature, on_step=False, on_epoch=True)
        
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


def create_video_ssl_model(method: str = "supcon", max_epochs: int = 100, **kwargs):
    """
    Factory for creating SSL models.
    
    Args:
        method: 'supcon' (supervised), 'simclr' (instance), or 'simclr_hard' (instance + hard negatives)
        max_epochs: Number of training epochs
        **kwargs: Additional model hyperparameters
    """
    valid_methods = ["supcon", "simclr", "simclr_hard"]
    if method not in valid_methods:
        raise ValueError(f"Method must be one of {valid_methods}. Got: {method}")
    
    return VideoSimCLR(loss_type=method, max_epochs=max_epochs, **kwargs)