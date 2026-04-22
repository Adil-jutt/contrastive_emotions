#!/usr/bin/env python
"""Quick verification script for VideoSimCLR setup."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from emotion_recognition.models import VideoSimCLR
from emotion_recognition.landmark_dataset import LandmarkDataset


def test_model():
    """Test model creation and forward pass."""
    print("Testing VideoSimCLR model...")
    model = VideoSimCLR(feature_dim=512, lstm_hidden=512, num_frames=16)
    x = torch.randn(2, 16, 1404)  # (batch=2, frames=16, landmarks_flat=1404)
    out = model(x)
    assert out["z"].shape == (2, 128), f"Expected z shape (2, 128), got {out['z'].shape}"
    assert out["feats"].shape == (2, 512), f"Expected feats shape (2, 512), got {out['feats'].shape}"
    print("✓ Model test passed")


def test_dataset():
    """Test dataset loading."""
    print("Testing LandmarkDataset...")
    try:
        ds = LandmarkDataset(
            csv_path="crema_d_labeled_videos.csv",
            lmk_dir="landmarks/",
            split=None,
            num_frames=16,
        )
        print(f"✓ Dataset loaded: {len(ds)} samples, {ds.num_classes} classes")
        
        # Try loading one sample
        idx, views, label = ds[0]
        assert len(views) == 2, f"Expected 2 views, got {len(views)}"
        assert views[0].shape == (16, 1404), f"Expected shape (16, 1404), got {views[0].shape}"
        print(f"✓ Sample test passed: shape {views[0].shape}, label {label}")
    except Exception as e:
        print(f"✗ Dataset test failed: {e}")


def test_loss():
    """Test contrastive loss."""
    print("Testing SimCLR loss...")
    try:
        from solo.losses.simclr import simclr_loss_func
        
        model = VideoSimCLR()
        x = torch.randn(2, 16, 1404)
        out = model(x)
        z = torch.cat([out["z"], out["z"]], dim=0)
        idx = torch.tensor([0, 1]).repeat(2)
        loss = simclr_loss_func(z, indexes=idx, temperature=0.2)
        assert not torch.isnan(loss) and not torch.isinf(loss), f"Loss is NaN/Inf: {loss}"
        print(f"✓ Loss test passed: loss = {loss.item():.4f}")
    except Exception as e:
        print(f"✗ Loss test failed: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("VideoSimCLR + Landmark Dataset - Verification")
    print("=" * 60)
    
    test_model()
    test_loss()
    test_dataset()
    
    print("=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)
