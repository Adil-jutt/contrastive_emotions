"""
Real-time emotion recognition from video or webcam.

Processes one frame at a time:
  1. MediaPipe FaceMesh on the frame
  2. Append landmarks to a rolling buffer
  3. Every `stride_frames`, run the encoder + probe on the buffer
  4. Overlay the result and display immediately — no pre-extraction

Usage:
  # Video file
  python emotion_recognition/infer.py \
    --video test/clip.mp4 \
    --ckpt checkpoints/finetune-v3/encoder_finetuned.ckpt \
    --probe checkpoints/finetune-v3/probe_best.pt \
    --num_frames 32

  # Webcam (use --video 0)
  python emotion_recognition/infer.py \
    --video 0 \
    --ckpt checkpoints/finetune-v3/encoder_finetuned.ckpt \
    --probe checkpoints/finetune-v3/probe_best.pt \
    --num_frames 32

Window controls:  Q / Esc = quit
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from emotion_recognition.landmark_dataset import LandmarkNormalizer, _uniform_indices
from emotion_recognition.landmark_indices import EMOTION_LANDMARK_INDICES
from emotion_recognition.models import VideoSimCLR

# Emotion colours — BGR for OpenCV
COLORS = {
    "Angry":     (54,  57,  230),
    "Disgusted": (236, 56,  131),
    "Fearful":   (0,   133, 251),
    "Happy":     (83,  198, 45),
    "Neutral":   (240, 201, 76),
    "Sad":       (255, 134, 58),
}
DEFAULT_COLOR = (180, 180, 180)


# ---------------------------------------------------------------------------
# Load probe
# ---------------------------------------------------------------------------

def load_probe(probe_path: str, device):
    saved = torch.load(probe_path, map_location="cpu", weights_only=False)
    feat_dim    = saved["feat_dim"]
    num_classes = saved["num_classes"]
    label_map   = saved["label_map"]
    val_acc     = saved.get("val_acc", float("nan"))
    epoch       = saved.get("epoch", "?")

    probe = nn.Linear(feat_dim, num_classes)
    probe.load_state_dict(saved["state_dict"])
    probe.to(device).eval()

    print(f"  Probe: {feat_dim}D → {num_classes} classes  "
          f"(val acc {val_acc*100:.1f}%  epoch {epoch})")
    print(f"  Classes: {[label_map[i] for i in sorted(label_map)]}")
    return probe, label_map


# ---------------------------------------------------------------------------
# Single-window inference (called on the rolling buffer)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_buffer(lmk_buffer, num_frames, normalizer, model, probe, label_map, device):
    """Score a rolling window of raw (468, 3) landmark frames."""
    window = np.stack(lmk_buffer)                         # (T, 468, 3)
    lmk = window[:, EMOTION_LANDMARK_INDICES, :]          # (T, N, 3)
    lmk = normalizer(lmk)
    idx = _uniform_indices(lmk.shape[0], num_frames)
    lmk = lmk[idx]                                        # (num_frames, N, 3)

    x = torch.from_numpy(lmk).float().view(num_frames, -1).unsqueeze(0).to(device)
    feats  = model(x)["feats"]
    logits = probe(feats)
    probs  = F.softmax(logits, dim=1)[0].cpu()

    scores = {label_map[i]: probs[i].item() for i in range(len(label_map))}
    best   = max(scores, key=scores.get)
    return best, scores[best], scores


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------

def annotate(frame, bbox, emotion, confidence, scores):
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    color = COLORS.get(emotion, DEFAULT_COLOR)
    font  = cv2.FONT_HERSHEY_DUPLEX

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    clen = max(12, (x2 - x1) // 6)
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx + dx*clen, cy), color, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy*clen), color, 3)

    label = f"{emotion}  {confidence:.0%}"
    fs    = max(0.5, min(0.8, (x2 - x1) / 280))
    (tw, th), bl = cv2.getTextSize(label, font, fs, 2)
    lx = x1
    ly = max(th + 8, y1 - 10)

    ov = frame.copy()
    cv2.rectangle(ov, (lx - 4, ly - th - 4), (lx + tw + 4, ly + bl + 4),
                  (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, label, (lx, ly), font, fs, color, 2, cv2.LINE_AA)

    bar_w = x2 - x1
    bar_h = max(5, int(bar_w * 0.03))
    bar_y = ly + bl + 5
    if bar_y + bar_h < fh:
        cv2.rectangle(frame, (x1, bar_y), (x1 + bar_w, bar_y + bar_h),
                      (50, 50, 50), cv2.FILLED)
        fill = int(bar_w * confidence)
        if fill > 0:
            cv2.rectangle(frame, (x1, bar_y), (x1 + fill, bar_y + bar_h),
                          color, cv2.FILLED)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    px, py, row_h = fw - 185, 10, 21
    for emo, score in ranked:
        ec     = COLORS.get(emo, DEFAULT_COLOR)
        is_top = emo == emotion
        txt    = f"{'>' if is_top else ' '} {emo:<10} {score:.2f}"
        (tw2, th2), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)

        ov2 = frame.copy()
        cv2.rectangle(ov2, (px - 3, py - 2), (px + tw2 + 3, py + th2 + 2),
                      (20, 20, 20), cv2.FILLED)
        cv2.addWeighted(ov2, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, txt, (px, py + th2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    ec if is_top else (130, 130, 130),
                    2 if is_top else 1, cv2.LINE_AA)
        py += row_h


def draw_waiting(frame, n_buffered, n_needed):
    msg = f"Buffering... {n_buffered}/{n_needed} frames"
    cv2.putText(frame, msg, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2, cv2.LINE_AA)


def draw_fps(frame, fps_display):
    cv2.putText(frame, f"{fps_display:.0f} fps", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Real-time loop
# ---------------------------------------------------------------------------

def run(video_source, model, probe, label_map, num_frames,
        buffer_frames, stride_frames, device):
    """Frame-by-frame real-time inference loop."""
    try:
        src = int(video_source)   # webcam index
    except ValueError:
        src = video_source        # file path

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video_source}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"  Source: {W}×{H}  @  {fps:.1f} fps")
    print(f"  Buffer: {buffer_frames} frames  |  Inference every {stride_frames} frames")

    normalizer = LandmarkNormalizer()
    lmk_buffer = deque(maxlen=buffer_frames)   # rolling window
    last_bbox  = (W // 4, H // 4, 3 * W // 4, 3 * H // 4)
    last_pred  = None    # (emotion, confidence, scores) — None until first prediction
    frame_idx  = 0
    t_prev     = time.perf_counter()

    mp_mesh = mp.solutions.face_mesh
    with mp_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as mesh:
        cv2.namedWindow("Emotion Recognition", cv2.WINDOW_NORMAL)

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Landmark extraction for this single frame
            result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.multi_face_landmarks:
                pts    = result.multi_face_landmarks[0].landmark
                coords = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
                xs, ys = coords[:, 0] * W, coords[:, 1] * H
                px = int((xs.max() - xs.min()) * 0.12)
                py = int((ys.max() - ys.min()) * 0.12)
                last_bbox = (
                    max(0,  int(xs.min()) - px),
                    max(0,  int(ys.min()) - py),
                    min(W,  int(xs.max()) + px),
                    min(H,  int(ys.max()) + py),
                )
            else:
                coords = np.zeros((468, 3), dtype=np.float32)

            lmk_buffer.append(coords)

            # Run model inference at stride intervals once buffer is ready
            if len(lmk_buffer) >= num_frames and frame_idx % stride_frames == 0:
                last_pred = score_buffer(
                    lmk_buffer, num_frames, normalizer,
                    model, probe, label_map, device,
                )

            # Draw
            display = frame.copy()
            if last_pred is None:
                draw_waiting(display, len(lmk_buffer), num_frames)
            else:
                emotion, confidence, scores = last_pred
                annotate(display, last_bbox, emotion, confidence, scores)

            t_now = time.perf_counter()
            draw_fps(display, 1.0 / max(t_now - t_prev, 1e-6))
            t_prev = t_now

            cv2.imshow("Emotion Recognition", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break

            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--video",   required=True,
                   help="Path to video file, or webcam index (0, 1, ...)")
    p.add_argument("--ckpt",    required=True, help="Encoder checkpoint (.ckpt)")
    p.add_argument("--probe",   required=True, help="probe_best.pt from training/fine-tuning")
    p.add_argument("--num_frames",    type=int, default=32,
                   help="Must match the value used during training")
    p.add_argument("--buffer_frames", type=int, default=64,
                   help="Rolling window length (>= num_frames)")
    p.add_argument("--stride_frames", type=int, default=8,
                   help="Run inference every N frames (lower = smoother, higher = faster)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)

    print(f"Loading encoder: {args.ckpt}")
    model = VideoSimCLR.load_from_checkpoint(args.ckpt, map_location=device)
    model.to(device).eval()

    print(f"Loading probe: {args.probe}")
    probe, label_map = load_probe(args.probe, device)

    run(
        video_source=args.video,
        model=model,
        probe=probe,
        label_map=label_map,
        num_frames=args.num_frames,
        buffer_frames=max(args.num_frames, args.buffer_frames),
        stride_frames=max(1, args.stride_frames),
        device=device,
    )


if __name__ == "__main__":
    main()
