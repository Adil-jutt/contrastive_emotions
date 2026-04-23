"""
Long-video emotion inference with face bounding box overlay.

Uses a sliding temporal window of `num_frames` frames to predict emotion
continuously across a video. Draws a bounding box around the face and
displays the predicted emotion + confidence bar above it on every frame.

Pipeline per frame:
  1. MediaPipe FaceMesh → 468 landmarks + face bounding box
  2. Sliding window buffer of `num_frames` frames → normalize → encode
  3. Nearest-prototype cosine similarity → emotion + confidence
  4. Smooth predictions with exponential moving average across time
  5. Render bbox + emotion label + confidence bar → write output frame

Usage:
  python emotion_recognition/infer_video.py \\
    --video input.mp4 \\
    --ckpt checkpoints/supcon-lstm/last-v2.ckpt \\
    --csv crema_d_labeled_videos.csv \\
    --lmk_dir landmarks/ \\
    --output output_annotated.mp4

  # Faster: skip prototype computation, use pre-saved prototypes
  python emotion_recognition/infer_video.py \\
    --video input.mp4 \\
    --ckpt checkpoints/supcon-lstm/last-v2.ckpt \\
    --prototypes_pt prototypes.pt \\       # saved from a previous run
    --output output_annotated.mp4
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from emotion_recognition.landmark_dataset import (
    LandmarkDataset,
    LandmarkNormalizer,
    collate_landmark,
    _uniform_indices,
)
from emotion_recognition.models import VideoSimCLR

# ---------------------------------------------------------------------------
# Emotion colours (BGR for OpenCV)
# ---------------------------------------------------------------------------

EMOTION_COLORS_BGR = {
    "Angry":     (54,  57,  230),   # red
    "Disgusted": (236, 56,  131),   # purple
    "Fearful":   (0,   133, 251),   # orange
    "Happy":     (83,  198, 45),    # green
    "Neutral":   (240, 201, 76),    # cyan
    "Sad":       (255, 134, 58),    # blue
}
DEFAULT_COLOR_BGR = (200, 200, 200)

EMOTION_EMOJI = {
    "Angry":     "Angry",
    "Disgusted": "Disgusted",
    "Fearful":   "Fearful",
    "Happy":     "Happy",
    "Neutral":   "Neutral",
    "Sad":       "Sad",
}


# ---------------------------------------------------------------------------
# Prototype computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_prototypes(
    model: VideoSimCLR,
    csv_path: str,
    lmk_dir: str,
    num_frames: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    save_path: str | None = None,
) -> tuple[dict, dict]:
    """Compute per-class mean L2-normalized embeddings over the training set."""
    print("Computing class prototypes from training landmarks...")
    ds = LandmarkDataset(
        csv_path=csv_path,
        lmk_dir=lmk_dir,
        split=None,
        num_frames=num_frames,
        transform=None,
    )
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        collate_fn=collate_landmark,
    )

    model.eval()
    class_feats: dict[int, list] = {i: [] for i in range(ds.num_classes)}

    t0 = time.time()
    for _, views, labels in loader:
        x = views[0].to(device)
        feats = F.normalize(model(x)["feats"], dim=1)
        for i, lbl in enumerate(labels.tolist()):
            class_feats[lbl].append(feats[i].cpu())

    prototypes, label_map = {}, {v: k for k, v in ds._emotion_to_idx.items()}
    for lbl, feats in class_feats.items():
        proto = torch.stack(feats).mean(dim=0)
        prototypes[lbl] = F.normalize(proto, dim=0)

    print(f"  Done in {time.time()-t0:.1f}s  |  classes: {[label_map[i] for i in sorted(label_map)]}")

    if save_path:
        torch.save({"prototypes": prototypes, "label_map": label_map}, save_path)
        print(f"  Prototypes saved to {save_path}")

    return prototypes, label_map


# ---------------------------------------------------------------------------
# Frame rendering helpers
# ---------------------------------------------------------------------------

def _put_text_with_bg(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    font_scale: float,
    color_bgr: tuple,
    thickness: int = 2,
    padding: int = 6,
):
    """Draw text with a dark semi-transparent background rectangle."""
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    # Background rect
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - padding, y - th - padding),
        (x + tw + padding, y + baseline + padding),
        (20, 20, 20),
        cv2.FILLED,
    )
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    # Text
    cv2.putText(frame, text, (x, y), font, font_scale, color_bgr, thickness, cv2.LINE_AA)


def _draw_confidence_bar(
    frame: np.ndarray,
    x: int, y: int,
    width: int, height: int,
    value: float,          # 0..1
    color_bgr: tuple,
):
    """Draw a horizontal confidence bar."""
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), cv2.FILLED)
    filled = int(width * max(0.0, min(1.0, value)))
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + height), color_bgr, cv2.FILLED)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (120, 120, 120), 1)


def annotate_frame(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],   # x1, y1, x2, y2
    emotion: str,
    confidence: float,
    all_scores: dict[str, float],
    color_bgr: tuple,
    show_all_scores: bool = True,
):
    """Draw face bounding box, emotion label, and confidence bar on frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    # --- Bounding box ---
    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
    # Corner accents
    corner_len = max(10, (x2 - x1) // 6)
    for cx, cy, dx, dy in [
        (x1, y1,  1,  1), (x2, y1, -1,  1),
        (x1, y2,  1, -1), (x2, y2, -1, -1),
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), color_bgr, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), color_bgr, 3)

    # --- Emotion label above bbox ---
    label_text = f"{emotion}  {confidence:.0%}"
    font_scale = max(0.5, min(0.9, (x2 - x1) / 300))
    label_y = max(30, y1 - 10)
    _put_text_with_bg(frame, label_text, (x1, label_y), font_scale, color_bgr, thickness=2)

    # Confidence bar directly under the label
    bar_w = x2 - x1
    bar_h = max(6, int((x2 - x1) * 0.04))
    bar_y = label_y + 8
    if bar_y + bar_h < h:
        _draw_confidence_bar(frame, x1, bar_y, bar_w, bar_h, confidence, color_bgr)

    # --- Mini score panel for all emotions (top-right corner) ---
    if show_all_scores and all_scores:
        panel_x = w - 200
        panel_y = 15
        panel_w = 185
        row_h = 22

        sorted_scores = sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True)

        for rank, (emo, score) in enumerate(sorted_scores):
            ry = panel_y + rank * row_h
            emo_color = EMOTION_COLORS_BGR.get(emo, DEFAULT_COLOR_BGR)
            is_top = emo == emotion

            emo_label = f"{'>' if is_top else ' '} {emo:<10} {score:.2f}"
            _put_text_with_bg(
                frame, emo_label, (panel_x, ry + row_h - 6),
                0.42,
                emo_color if is_top else (160, 160, 160),
                thickness=1 + int(is_top),
                padding=3,
            )

    return frame


# ---------------------------------------------------------------------------
# Core video processing
# ---------------------------------------------------------------------------

def process_video(
    video_path: str,
    output_path: str,
    model: VideoSimCLR,
    prototypes: dict,
    label_map: dict,
    device: torch.device,
    num_frames: int = 16,
    window_stride: int = 4,     # re-predict every N frames
    ema_alpha: float = 0.3,     # smoothing: lower = more smoothing
    show_all_scores: bool = True,
    show_window: bool = False,
):
    """
    Process a long video frame-by-frame:
      - Sliding window of `num_frames` for landmark-based emotion prediction
      - Re-predict every `window_stride` frames (amortises GPU cost)
      - EMA smoothing of per-class scores across time
      - Annotate each frame with bbox + emotion label + scores
    """
    normalizer = LandmarkNormalizer()
    mp_face_mesh = mp.solutions.face_mesh

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (fw, fh))

    print(f"\nProcessing: {video_path}")
    print(f"  {total_frames} frames @ {fps:.1f} fps  |  {fw}×{fh}")
    print(f"  Window: {num_frames} frames  |  Stride: {window_stride} frames")
    print(f"  Output: {output_path}\n")

    # Sliding buffer: stores (lmk_array, bbox) per frame
    lmk_buffer: deque = deque(maxlen=num_frames)
    bbox_buffer: deque = deque(maxlen=num_frames)

    # Current prediction state
    n_emotions = len(prototypes)
    ema_scores = np.zeros(n_emotions)           # smoothed scores per class
    current_emotion = list(label_map.values())[0]
    current_confidence = 0.0
    current_bbox = (fw // 4, fh // 4, 3 * fw // 4, 3 * fh // 4)  # fallback
    frames_since_predict = window_stride        # trigger predict on first full window

    model.eval()

    t_start = time.time()
    frame_idx = 0

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ---- MediaPipe landmark extraction ----
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            face_detected = result.multi_face_landmarks is not None
            if face_detected:
                lmk_mp = result.multi_face_landmarks[0].landmark
                coords = np.array([[l.x, l.y, l.z] for l in lmk_mp], dtype=np.float32)

                # Compute pixel bounding box from landmark extents
                xs = coords[:, 0] * fw
                ys = coords[:, 1] * fh
                pad_x = int((xs.max() - xs.min()) * 0.12)
                pad_y = int((ys.max() - ys.min()) * 0.12)
                x1 = max(0, int(xs.min()) - pad_x)
                y1 = max(0, int(ys.min()) - pad_y)
                x2 = min(fw, int(xs.max()) + pad_x)
                y2 = min(fh, int(ys.max()) + pad_y)

                lmk_buffer.append(coords)
                bbox_buffer.append((x1, y1, x2, y2))
                current_bbox = (x1, y1, x2, y2)
            else:
                # No face: pad buffer with zeros to keep temporal continuity
                if lmk_buffer:
                    lmk_buffer.append(np.zeros((468, 3), dtype=np.float32))
                    bbox_buffer.append(current_bbox)

            # ---- Predict when buffer is full & stride elapsed ----
            frames_since_predict += 1
            if len(lmk_buffer) == num_frames and frames_since_predict >= window_stride:
                frames_since_predict = 0

                # Stack, normalize, subsample
                lmk_seq = np.stack(list(lmk_buffer), axis=0)    # (num_frames, 468, 3)
                lmk_seq = normalizer(lmk_seq)                    # face-relative coords
                lmk_t = torch.from_numpy(lmk_seq).float()        # (num_frames, 468, 3)
                lmk_flat = lmk_t.view(num_frames, -1).unsqueeze(0).to(device)  # (1, T, 1404)

                with torch.no_grad():
                    feat = F.normalize(model(lmk_flat)["feats"][0], dim=0).cpu()

                # Cosine similarity against all prototypes
                raw_scores = np.array([
                    (feat @ prototypes[i]).item()
                    for i in range(n_emotions)
                ])

                # Shift to [0, 1] range for display
                raw_scores_display = (raw_scores - raw_scores.min())
                denom = raw_scores_display.max()
                if denom > 1e-6:
                    raw_scores_display /= denom

                # EMA smoothing
                ema_scores = ema_alpha * raw_scores_display + (1 - ema_alpha) * ema_scores

                best_idx = int(np.argmax(ema_scores))
                current_emotion = label_map[best_idx]
                current_confidence = float(ema_scores[best_idx])

            # ---- Build all_scores dict for panel display ----
            all_scores = {label_map[i]: float(ema_scores[i]) for i in range(n_emotions)}

            # ---- Annotate frame ----
            color = EMOTION_COLORS_BGR.get(current_emotion, DEFAULT_COLOR_BGR)
            annotate_frame(
                frame,
                bbox=current_bbox,
                emotion=current_emotion,
                confidence=current_confidence,
                all_scores=all_scores if face_detected or lmk_buffer else {},
                color_bgr=color,
                show_all_scores=show_all_scores,
            )

            # Frame counter
            elapsed = time.time() - t_start
            fps_proc = frame_idx / elapsed if elapsed > 0 else 0
            eta = (total_frames - frame_idx) / fps_proc if fps_proc > 0 else 0
            status = (
                f"\r  Frame {frame_idx+1:5d}/{total_frames}  "
                f"| {fps_proc:.1f} fps  "
                f"| ETA {eta:.0f}s  "
                f"| {current_emotion} ({current_confidence:.0%})"
            )
            print(status, end="", flush=True)

            out.write(frame)
            frame_idx += 1

    cap.release()
    out.release()

    elapsed = time.time() - t_start
    print(f"\n\nDone! {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps avg)")
    print(f"Output saved to: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Long-video emotion inference with face bbox overlay",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video",   required=True, help="Input video path")
    p.add_argument("--output",  default="output_emotion.mp4", help="Output annotated video path")
    p.add_argument("--ckpt",    required=True, help="Path to .ckpt checkpoint")
    p.add_argument("--num_frames", type=int, default=16,
                   help="Sliding window length (frames fed to encoder)")
    p.add_argument("--window_stride", type=int, default=4,
                   help="Re-predict every N frames (lower = smoother, slower)")
    p.add_argument("--ema_alpha", type=float, default=0.3,
                   help="EMA smoothing factor (0=max smooth, 1=no smooth)")
    p.add_argument("--no_score_panel", action="store_true",
                   help="Hide the top-right emotion score panel")

    g = p.add_argument_group("Prototype source (choose one)")
    g.add_argument("--csv",          default="crema_d_labeled_videos.csv",
                   help="Training CSV — used to compute prototypes")
    g.add_argument("--lmk_dir",      default="landmarks/",
                   help="Landmark .npy directory — used to compute prototypes")
    g.add_argument("--prototypes_pt", default=None,
                   help="Path to pre-saved prototypes.pt (skip recomputation)")
    g.add_argument("--save_prototypes", default=None,
                   help="Save computed prototypes to this .pt file for reuse")
    g.add_argument("--batch_size",   type=int, default=64)
    g.add_argument("--num_workers",  type=int, default=4)

    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # Load model
    print(f"Loading checkpoint: {args.ckpt}")
    model = VideoSimCLR.load_from_checkpoint(args.ckpt, map_location=device)
    model.to(device)
    model.eval()
    print(f"  loss_type={model.hparams.loss_type}  temperature={model.hparams.temperature}")

    # Load or compute prototypes
    if args.prototypes_pt:
        print(f"Loading prototypes from: {args.prototypes_pt}")
        saved = torch.load(args.prototypes_pt, map_location="cpu", weights_only=False)
        prototypes = {k: v for k, v in saved["prototypes"].items()}
        label_map  = saved["label_map"]
        print(f"  Classes: {[label_map[i] for i in sorted(label_map)]}")
    else:
        prototypes, label_map = compute_prototypes(
            model=model,
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            num_frames=args.num_frames,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            save_path=args.save_prototypes,
        )

    # Process video
    process_video(
        video_path=args.video,
        output_path=args.output,
        model=model,
        prototypes=prototypes,
        label_map=label_map,
        device=device,
        num_frames=args.num_frames,
        window_stride=args.window_stride,
        ema_alpha=args.ema_alpha,
        show_all_scores=not args.no_score_panel,
    )


if __name__ == "__main__":
    main()
