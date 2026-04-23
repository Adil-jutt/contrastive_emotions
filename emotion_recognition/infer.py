"""
Emotion inference with sliding window over video frames.
Displays an OpenCV window with:
  - Face bounding box (colour-coded per emotion)
  - Emotion label + confidence above the box
  - Score panel in top-right corner

Usage:
  python emotion_recognition/infer.py \
    --video test/clip.mp4 \
    --ckpt checkpoints/supcon-lstm/last-v2.ckpt \
    --probe checkpoints/supcon-lstm/probe_best.pt

Window controls:  Q / Esc = quit
"""

import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from emotion_recognition.landmark_dataset import LandmarkNormalizer, _uniform_indices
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
# Step 1 — Extract landmarks + bboxes from every frame
# ---------------------------------------------------------------------------

def extract(video_path: str):
    """
    Run MediaPipe FaceMesh on every frame.

    Returns
    -------
    frames  : list of BGR np.ndarray
    lmks    : np.ndarray (T, 468, 3)  — raw normalised coords (0-1)
    bboxes  : list of (x1, y1, x2, y2) pixel tuples, one per frame
    fps     : float
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  {total} frames  @  {fps:.1f} fps  |  {W}×{H}")

    mp_mesh = mp.solutions.face_mesh
    frames, lmks, bboxes = [], [], []
    last_bbox = (W // 4, H // 4, 3 * W // 4, 3 * H // 4)

    with mp_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if result.multi_face_landmarks:
                pts = result.multi_face_landmarks[0].landmark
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
                lmks.append(coords)
            else:
                lmks.append(np.zeros((468, 3), dtype=np.float32))

            frames.append(frame)
            bboxes.append(last_bbox)

    cap.release()
    return frames, np.stack(lmks), bboxes, fps


# ---------------------------------------------------------------------------
# Step 2 — Load linear probe head
# ---------------------------------------------------------------------------

def load_probe(probe_path: str, device):
    """
    Load the linear probe saved by LinearProbeCallback during training.

    Returns
    -------
    probe     : nn.Linear (feat_dim → num_classes), eval mode on device
    label_map : dict {int → emotion_name}
    """
    saved = torch.load(probe_path, map_location="cpu", weights_only=False)
    feat_dim    = saved["feat_dim"]
    num_classes = saved["num_classes"]
    label_map   = saved["label_map"]   # {idx: emotion_name}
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
# Step 3 — Sliding-window inference over landmark array
# ---------------------------------------------------------------------------

@torch.no_grad()
def sliding_window_predict(lmks, fps, num_frames,
                           buffer_frames, stride_frames,
                           model, probe, label_map, device):
    """
    Slide a window of `buffer_frames` raw frames across the landmark timeline.
    For each window: normalise → subsample to num_frames → encode → linear probe.

    Returns per_frame_pred: list of (emotion, confidence, scores_dict)
    one entry per raw frame.
    """
    normalizer = LandmarkNormalizer()
    T = lmks.shape[0]
    buffer_frames = max(num_frames, buffer_frames)
    stride_frames = max(1, stride_frames)

    print(f"  Sliding window: buffer={buffer_frames}fr  stride={stride_frames}fr  "
          f"total={T}fr ({T/fps:.1f}s)")

    # --- build segment list ---
    segments = []   # (start_frame, end_frame, emotion, confidence, scores)
    start = 0
    while start + buffer_frames <= T:
        end = start + buffer_frames
        _score_segment(lmks[start:end], start, end,
                       num_frames, normalizer, model, probe,
                       label_map, device, segments)
        start += stride_frames

    # tail
    if start < T and (T - start) >= num_frames:
        _score_segment(lmks[start:], start, T,
                       num_frames, normalizer, model, probe,
                       label_map, device, segments)

    if not segments:
        # Video shorter than buffer — score the whole thing
        _score_segment(lmks, 0, T,
                       num_frames, normalizer, model, probe,
                       label_map, device, segments)

    # --- map every frame to its nearest segment ---
    per_frame = []
    seg_i = 0
    for f in range(T):
        while seg_i < len(segments) - 1 and f >= segments[seg_i][1]:
            seg_i += 1
        per_frame.append(segments[seg_i][2:])   # (emotion, confidence, scores)

    return per_frame


@torch.no_grad()
def _score_segment(window, start, end, num_frames, normalizer,
                   model, probe, label_map, device, out):
    lmk = normalizer(window)
    idx = _uniform_indices(lmk.shape[0], num_frames)
    lmk = lmk[idx]
    x = torch.from_numpy(lmk).float().view(num_frames, -1).unsqueeze(0).to(device)

    feats = model(x)["feats"]          # (1, feat_dim)  — 768D LSTM output
    logits = probe(feats)              # (1, num_classes)
    probs = F.softmax(logits, dim=1)[0].cpu()

    scores = {label_map[i]: probs[i].item() for i in range(len(label_map))}
    best = max(scores, key=scores.get)
    out.append((start, end, best, scores[best], scores))


# ---------------------------------------------------------------------------
# Step 4 — Draw annotation on a frame (bbox + label + score panel)
# ---------------------------------------------------------------------------

def annotate(frame, bbox, emotion, confidence, scores):
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    color = COLORS.get(emotion, DEFAULT_COLOR)
    font  = cv2.FONT_HERSHEY_DUPLEX

    # --- bounding box ---
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # corner accents
    clen = max(12, (x2 - x1) // 6)
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx + dx*clen, cy), color, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy*clen), color, 3)

    # --- label above bbox ---
    label = f"{emotion}  {confidence:.0%}"
    fs    = max(0.5, min(0.8, (x2 - x1) / 280))
    (tw, th), bl = cv2.getTextSize(label, font, fs, 2)
    lx = x1
    ly = max(th + 8, y1 - 10)

    # dark background for text
    ov = frame.copy()
    cv2.rectangle(ov, (lx - 4, ly - th - 4), (lx + tw + 4, ly + bl + 4),
                  (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, label, (lx, ly), font, fs, color, 2, cv2.LINE_AA)

    # confidence bar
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

    # --- score panel (top-right) ---
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    px, py, row_h = fw - 185, 10, 21
    for emo, score in ranked:
        ec      = COLORS.get(emo, DEFAULT_COLOR)
        is_top  = emo == emotion
        txt     = f"{'>' if is_top else ' '} {emo:<10} {score:.2f}"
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


# ---------------------------------------------------------------------------
# Step 5 — Play annotated video in OpenCV window
# ---------------------------------------------------------------------------

def play(frames, bboxes, per_frame_pred, fps):
    wait_ms = max(1, int(1000 / fps))
    cv2.namedWindow("Emotion Recognition", cv2.WINDOW_NORMAL)
    print(f"\nPlaying {len(frames)} frames — press Q or Esc to quit.")

    for i, frame in enumerate(frames):
        display = frame.copy()
        emotion, confidence, scores = per_frame_pred[i]
        annotate(display, bboxes[i], emotion, confidence, scores)
        cv2.imshow("Emotion Recognition", display)
        if cv2.waitKey(wait_ms) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--video",   required=True)
    p.add_argument("--ckpt",    required=True,
                   help="Encoder checkpoint (.ckpt)")
    p.add_argument("--probe",   required=True,
                   help="Linear probe checkpoint (probe_best.pt from training)")
    p.add_argument("--num_frames",    type=int, default=16,
                   help="Frames subsampled from each window and fed to encoder")
    p.add_argument("--buffer_frames", type=int, default=32,
                   help="Sliding window length in frames (temporal context)")
    p.add_argument("--stride_frames", type=int, default=8,
                   help="Step between windows (smaller = smoother)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)

    # 1. Load encoder
    print(f"Loading encoder: {args.ckpt}")
    model = VideoSimCLR.load_from_checkpoint(args.ckpt, map_location=device)
    model.to(device).eval()

    # 2. Load linear probe
    print(f"Loading probe: {args.probe}")
    probe, label_map = load_probe(args.probe, device)

    # 3. Extract frames + landmarks
    print(f"\nExtracting landmarks: {args.video}")
    frames, lmks, bboxes, fps = extract(args.video)
    print(f"  {len(frames)} frames extracted")

    # 4. Sliding-window inference
    per_frame_pred = sliding_window_predict(
        lmks, fps, args.num_frames,
        args.buffer_frames, args.stride_frames,
        model, probe, label_map, device,
    )

    # 5. Display
    play(frames, bboxes, per_frame_pred, fps)


if __name__ == "__main__":
    main()
