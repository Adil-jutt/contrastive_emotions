"""
Inference script: predict emotion(s) from a video using a trained checkpoint.

Supports two modes:
  1. Whole-video  — one prediction for the entire clip (short videos)
  2. Sliding window — predictions every `stride_sec` seconds (long videos with
     multiple emotions). Use --stride_sec to enable this mode.

Pipeline:
  1. Extract MediaPipe face landmarks from every frame
  2. Normalize (nose-centered, IOD-scaled) — identical to training
  3. Slide a window of `buffer_sec` seconds across the timeline
  4. Encode each window → nearest-prototype cosine similarity → emotion

Usage:
  # Whole-video (short clip, one emotion)
  python emotion_recognition/infer.py \\
    --video clip.mp4 \\
    --ckpt checkpoints/supcon-lstm/last-v2.ckpt \\
    --csv crema_d_labeled_videos.csv --lmk_dir landmarks/

  # Sliding window (long video, multiple emotions)
  python emotion_recognition/infer.py \\
    --video long_video.mp4 \\
    --ckpt checkpoints/supcon-lstm/last-v2.ckpt \\
    --csv crema_d_labeled_videos.csv --lmk_dir landmarks/ \\
    --buffer_sec 1.0 --stride_sec 0.5
"""

import argparse
import sys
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

EMOTION_EMOJI = {
    "Angry":     "😠",
    "Disgusted": "🤢",
    "Fearful":   "😨",
    "Happy":     "😊",
    "Neutral":   "😐",
    "Sad":       "😢",
}


# ---------------------------------------------------------------------------
# Landmark extraction
# ---------------------------------------------------------------------------

def extract_landmarks(video_path: str) -> tuple[np.ndarray | None, float]:
    """
    Extract MediaPipe face landmarks from every frame of a video.

    Returns:
        lmk: np.ndarray (T, 468, 3) or None if no face found
        fps: float
    """
    mp_face_mesh = mp.solutions.face_mesh

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"  Video: {total_frames} frames @ {fps:.1f} fps  "
          f"({total_frames / fps:.1f}s)")

    landmarks_per_frame = []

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
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            if result.multi_face_landmarks:
                lmk = result.multi_face_landmarks[0].landmark
                coords = np.array([[l.x, l.y, l.z] for l in lmk], dtype=np.float32)
                landmarks_per_frame.append(coords)
            else:
                # No face: pad with zeros to preserve frame alignment
                if landmarks_per_frame:
                    landmarks_per_frame.append(np.zeros((468, 3), dtype=np.float32))

    cap.release()

    if not landmarks_per_frame:
        return None, fps

    return np.stack(landmarks_per_frame, axis=0), fps   # (T, 468, 3)


# ---------------------------------------------------------------------------
# Prototype computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_class_prototypes(
    model: VideoSimCLR,
    csv_path: str,
    lmk_dir: str,
    num_frames: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[dict, dict]:
    """Compute per-class mean L2-normalized embeddings over the training set."""
    print("\nComputing class prototypes from training set...")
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

    for _, views, labels in loader:
        x = views[0].to(device)
        feats = F.normalize(model(x)["feats"], dim=1)
        for i, lbl in enumerate(labels.tolist()):
            class_feats[lbl].append(feats[i].cpu())

    prototypes, label_map = {}, {v: k for k, v in ds._emotion_to_idx.items()}
    for lbl, feats in class_feats.items():
        proto = torch.stack(feats).mean(dim=0)
        prototypes[lbl] = F.normalize(proto, dim=0)

    print(f"  Prototypes computed for: {[label_map[i] for i in sorted(label_map)]}")
    return prototypes, label_map


# ---------------------------------------------------------------------------
# Scoring helper
# ---------------------------------------------------------------------------

def score_window(
    lmk_window: np.ndarray,       # (T_window, 468, 3) already normalized
    num_frames: int,
    model: VideoSimCLR,
    prototypes: dict,
    label_map: dict,
    device: torch.device,
    normalizer: LandmarkNormalizer,
) -> tuple[str, float, dict]:
    """
    Encode one landmark window and return (emotion, confidence, all_scores).
    `lmk_window` is the raw (un-normalized) landmark array for this window.
    """
    lmk = normalizer(lmk_window)                              # (T_w, 468, 3)
    idx = _uniform_indices(lmk.shape[0], num_frames)
    lmk = lmk[idx]                                            # (num_frames, 468, 3)
    x = torch.from_numpy(lmk).float().view(num_frames, -1).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = F.normalize(model(x)["feats"][0], dim=0).cpu()

    scores = {label_map[i]: (feat @ proto).item() for i, proto in prototypes.items()}
    best = max(scores, key=scores.get)
    # Normalise scores to [0,1] for display
    lo, hi = min(scores.values()), max(scores.values())
    denom = hi - lo if hi - lo > 1e-6 else 1.0
    norm_scores = {e: (s - lo) / denom for e, s in scores.items()}
    return best, norm_scores[best], norm_scores


# ---------------------------------------------------------------------------
# Whole-video inference (single prediction)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_whole(
    lmk: np.ndarray,
    num_frames: int,
    model: VideoSimCLR,
    prototypes: dict,
    label_map: dict,
    device: torch.device,
) -> dict:
    normalizer = LandmarkNormalizer()
    emotion, confidence, all_scores = score_window(
        lmk, num_frames, model, prototypes, label_map, device, normalizer
    )
    return {
        "prediction": emotion,
        "confidence": confidence,
        "scores": all_scores,
        "ranking": sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True),
    }


# ---------------------------------------------------------------------------
# Sliding-window inference (timeline of predictions)
# ---------------------------------------------------------------------------

def predict_sliding(
    lmk: np.ndarray,
    fps: float,
    num_frames: int,
    buffer_frames: int,
    stride_frames: int,
    model: VideoSimCLR,
    prototypes: dict,
    label_map: dict,
    device: torch.device,
) -> list[dict]:
    """
    Slide a window of `buffer_frames` frames across the full landmark timeline,
    stepping `stride_frames` at a time.

    buffer_frames : how many raw frames form one window (temporal context)
    stride_frames : step between window starts (controls overlap)
    num_frames    : frames subsampled from each window and fed to the encoder

    Returns a list of segment dicts:
      { start_sec, end_sec, prediction, confidence, scores, ranking }
    """
    normalizer = LandmarkNormalizer()
    T = lmk.shape[0]

    # Guard: buffer must be at least num_frames
    buffer_frames = max(num_frames, buffer_frames)
    stride_frames = max(1, stride_frames)

    print(f"\n  Sliding window: buffer={buffer_frames} frames ({buffer_frames/fps:.2f}s) | "
          f"stride={stride_frames} frames ({stride_frames/fps:.2f}s) | "
          f"total={T} frames ({T/fps:.1f}s)")

    segments = []
    start = 0
    while start + buffer_frames <= T:
        end = start + buffer_frames
        window = lmk[start:end]           # (buffer_frames, 468, 3)

        emotion, confidence, all_scores = score_window(
            window, num_frames, model, prototypes, label_map, device, normalizer
        )
        segments.append({
            "start_sec":  start / fps,
            "end_sec":    end   / fps,
            "prediction": emotion,
            "confidence": confidence,
            "scores":     all_scores,
            "ranking":    sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True),
        })
        start += stride_frames

    # Handle leftover tail if it has enough frames to encode
    if start < T and (T - start) >= num_frames:
        window = lmk[start:]
        emotion, confidence, all_scores = score_window(
            window, num_frames, model, prototypes, label_map, device, normalizer
        )
        segments.append({
            "start_sec":  start / fps,
            "end_sec":    T     / fps,
            "prediction": emotion,
            "confidence": confidence,
            "scores":     all_scores,
            "ranking":    sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True),
        })

    return segments


# ---------------------------------------------------------------------------
# Terminal display helpers
# ---------------------------------------------------------------------------

def _bar(value: float, width: int = 20) -> str:
    filled = int(max(0.0, min(1.0, value)) * width)
    return "█" * filled + "░" * (width - filled)


def print_single_result(result: dict):
    print("\n" + "=" * 55)
    print("  EMOTION PREDICTION")
    print("=" * 55)
    for rank, (emotion, score) in enumerate(result["ranking"], 1):
        emoji = EMOTION_EMOJI.get(emotion, "")
        marker = " ◄" if rank == 1 else ""
        print(f"  {rank}. {emoji} {emotion:<12}  {_bar(score)}  {score:.2f}{marker}")
    print("=" * 55)
    print(f"  Predicted : {result['prediction']}")
    print(f"  Confidence: {result['confidence']:.2f}")
    print("=" * 55)


def print_timeline(segments: list[dict]):
    print("\n" + "=" * 65)
    print(f"  {'Time':>12}   {'Emotion':<12}  {'Conf':>5}  Score bar")
    print("=" * 65)

    prev_emotion = None
    for seg in segments:
        t0 = seg["start_sec"]
        t1 = seg["end_sec"]
        emotion = seg["prediction"]
        conf = seg["confidence"]

        marker = "  ◄ changed" if emotion != prev_emotion and prev_emotion is not None else ""
        print(f"  {t0:5.1f}–{t1:4.1f}s   "
              f"{EMOTION_EMOJI.get(emotion,'')}{emotion:<11}  "
              f"{conf:5.2f}  {_bar(conf, 18)}{marker}")
        prev_emotion = emotion

    print("=" * 65)

    from collections import Counter
    counts = Counter(s["prediction"] for s in segments)
    total  = len(segments)
    print("\n  Emotion distribution across video:")
    for emotion, count in counts.most_common():
        pct = count / total
        print(f"    {EMOTION_EMOJI.get(emotion,'')}{emotion:<12}  "
              f"{_bar(pct, 20)}  {pct:.0%}  ({count} windows)")


# ---------------------------------------------------------------------------
# OpenCV visualisation
# ---------------------------------------------------------------------------

# BGR colours matching infer_video.py
_COLORS_BGR = {
    "Angry":     (54,  57,  230),
    "Disgusted": (236, 56,  131),
    "Fearful":   (0,   133, 251),
    "Happy":     (83,  198, 45),
    "Neutral":   (240, 201, 76),
    "Sad":       (255, 134, 58),
}
_DEFAULT_BGR = (180, 180, 180)


def _draw_score_panel(canvas: np.ndarray, scores: dict, predicted: str,
                      x: int, y: int, w: int):
    """Left panel: horizontal bar chart of all emotion scores."""
    emotions = sorted(scores.keys())
    row_h = 36
    bar_max_w = w - 120
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Title
    cv2.putText(canvas, "Emotion Scores", (x + 8, y + 22),
                font, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    for i, emo in enumerate(emotions):
        score = scores[emo]
        ry = y + row_h * (i + 1)
        color = _COLORS_BGR.get(emo, _DEFAULT_BGR)
        is_top = (emo == predicted)

        # Label
        label_color = color if is_top else (140, 140, 140)
        cv2.putText(canvas, emo, (x + 8, ry + 12),
                    font, 0.45, label_color,
                    2 if is_top else 1, cv2.LINE_AA)

        # Background track
        bx = x + 105
        cv2.rectangle(canvas, (bx, ry - 2), (bx + bar_max_w, ry + 14),
                      (50, 50, 50), cv2.FILLED)

        # Filled bar
        filled_w = int(bar_max_w * max(0.0, min(1.0, score)))
        if filled_w > 0:
            cv2.rectangle(canvas, (bx, ry - 2), (bx + filled_w, ry + 14),
                          color, cv2.FILLED)

        # Score text
        cv2.putText(canvas, f"{score:.2f}", (bx + bar_max_w + 6, ry + 12),
                    font, 0.4, label_color, 1, cv2.LINE_AA)

        # Arrow for top prediction
        if is_top:
            cv2.putText(canvas, "<", (bx + bar_max_w + 40, ry + 12),
                        font, 0.45, color, 2, cv2.LINE_AA)


def _draw_timeline_panel(canvas: np.ndarray, segments: list[dict],
                         current_idx: int,
                         x: int, y: int, w: int, h: int):
    """Right panel: colour-coded timeline strip + scrolling segment list."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    n = len(segments)
    if n == 0:
        return

    # Title
    cv2.putText(canvas, "Timeline", (x + 8, y + 22),
                font, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    # ---- Colour strip across the full width ----
    strip_y = y + 32
    strip_h = 18
    for i, seg in enumerate(segments):
        x1 = x + int(w * i / n)
        x2 = x + int(w * (i + 1) / n)
        color = _COLORS_BGR.get(seg["prediction"], _DEFAULT_BGR)
        cv2.rectangle(canvas, (x1, strip_y), (x2, strip_y + strip_h), color, cv2.FILLED)

    # Cursor on strip
    cx = x + int(w * (current_idx + 0.5) / n)
    cv2.line(canvas, (cx, strip_y - 4), (cx, strip_y + strip_h + 4), (255, 255, 255), 2)

    # ---- Scrolling segment list (show ~8 rows centred on current) ----
    list_y_start = strip_y + strip_h + 10
    row_h = 24
    visible = 8
    half = visible // 2
    start_i = max(0, min(current_idx - half, n - visible))
    end_i   = min(n, start_i + visible)

    for rank_i, seg_i in enumerate(range(start_i, end_i)):
        seg = segments[seg_i]
        ry  = list_y_start + rank_i * row_h
        emo = seg["prediction"]
        color = _COLORS_BGR.get(emo, _DEFAULT_BGR)
        is_current = (seg_i == current_idx)

        # Highlight current row
        if is_current:
            cv2.rectangle(canvas, (x + 2, ry - 2), (x + w - 2, ry + row_h - 4),
                          (60, 60, 60), cv2.FILLED)

        text = (f"  {seg['start_sec']:5.1f}s  {emo:<11}  "
                f"{seg['confidence']:.2f}")
        cv2.putText(canvas, text, (x + 6, ry + 14),
                    font, 0.42,
                    color if is_current else (130, 130, 130),
                    2 if is_current else 1, cv2.LINE_AA)


def show_opencv_window(segments: list[dict], title: str = "Emotion Inference"):
    """
    Interactive OpenCV window showing:
      Left  — bar chart of scores for the currently selected window
      Right — colour-coded timeline strip + scrollable segment list

    Keys:
      ← / → or A / D   navigate between segments
      Space             auto-play through segments
      Q / Esc           close
    """
    if not segments:
        print("No segments to display.")
        return

    W, H = 860, 340
    panel_w = W // 2

    current_idx = 0
    auto_play   = False
    delay_ms    = 400   # ms per segment in auto-play

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, W, H)

    while True:
        canvas = np.full((H, W, 3), 18, dtype=np.uint8)   # dark background

        seg = segments[current_idx]

        # Divider
        cv2.line(canvas, (panel_w, 0), (panel_w, H), (60, 60, 60), 1)

        # Header bar
        emo     = seg["prediction"]
        conf    = seg["confidence"]
        color   = _COLORS_BGR.get(emo, _DEFAULT_BGR)
        header  = (f"  Window {current_idx+1}/{len(segments)}    "
                   f"{seg['start_sec']:.1f}s – {seg['end_sec']:.1f}s    "
                   f"Predicted: {emo}  ({conf:.0%})")
        cv2.rectangle(canvas, (0, 0), (W, 32), (30, 30, 30), cv2.FILLED)
        cv2.rectangle(canvas, (0, 0), (6, 32), color, cv2.FILLED)
        cv2.putText(canvas, header, (12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

        # Footer hint
        hint = "  <- / -> navigate    Space = auto-play    Q = quit"
        cv2.putText(canvas, hint, (8, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)

        # Panels
        _draw_score_panel(canvas, seg["scores"], emo,
                          x=0, y=32, w=panel_w)
        _draw_timeline_panel(canvas, segments, current_idx,
                             x=panel_w + 1, y=32, w=panel_w - 1, h=H - 50)

        cv2.imshow(title, canvas)

        wait = delay_ms if auto_play else 0
        key  = cv2.waitKey(wait) & 0xFF

        if key in (ord("q"), ord("Q"), 27):           # Q / Esc → quit
            break
        elif key in (81, ord("a"), ord("A")):          # ← / A
            current_idx = max(0, current_idx - 1)
            auto_play = False
        elif key in (83, ord("d"), ord("D")):          # → / D
            current_idx = min(len(segments) - 1, current_idx + 1)
            auto_play = False
        elif key == ord(" "):                           # Space → toggle auto-play
            auto_play = not auto_play
        elif auto_play:
            current_idx += 1
            if current_idx >= len(segments):
                current_idx = len(segments) - 1
                auto_play = False

    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Predict emotion(s) from a video — whole-clip or sliding window",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video",  required=True, help="Path to input video file")
    p.add_argument("--ckpt",   required=True, help="Path to .ckpt checkpoint")
    p.add_argument("--num_frames", type=int, default=16,
                   help="Frames fed to the encoder per window")

    g = p.add_argument_group("Sliding window")
    g.add_argument("--buffer_frames", type=int, default=32,
                   help="Number of frames per window (temporal context per prediction). "
                        "Should be >= --num_frames.")
    g.add_argument("--stride_frames", type=int, default=16,
                   help="Step between windows in frames. "
                        "E.g. 16 = 50%% overlap with buffer_frames=32. "
                        "Set to buffer_frames for no overlap.")
    g.add_argument("--whole_video", action="store_true",
                   help="Ignore buffer/stride and predict on the full video as one clip.")

    g = p.add_argument_group("Prototype source")
    g.add_argument("--csv",          default="crema_d_labeled_videos.csv")
    g.add_argument("--lmk_dir",      default="landmarks/")
    g.add_argument("--prototypes_pt", default=None,
                   help="Pre-saved prototypes.pt — skips recomputation")
    g.add_argument("--save_prototypes", default=None,
                   help="Save computed prototypes to this path for reuse")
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
    print(f"  loss_type={model.hparams.loss_type}  "
          f"temperature={model.hparams.temperature}")

    # Load or compute prototypes
    if args.prototypes_pt:
        print(f"Loading prototypes from: {args.prototypes_pt}")
        saved = torch.load(args.prototypes_pt, map_location="cpu", weights_only=False)
        prototypes = saved["prototypes"]
        label_map  = saved["label_map"]
        print(f"  Classes: {[label_map[i] for i in sorted(label_map)]}")
    else:
        prototypes, label_map = compute_class_prototypes(
            model=model,
            csv_path=args.csv,
            lmk_dir=args.lmk_dir,
            num_frames=args.num_frames,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        if args.save_prototypes:
            torch.save({"prototypes": prototypes, "label_map": label_map},
                       args.save_prototypes)
            print(f"  Prototypes saved to {args.save_prototypes}")

    # Extract landmarks
    print(f"\nExtracting landmarks from: {args.video}")
    lmk, fps = extract_landmarks(args.video)
    if lmk is None:
        print("ERROR: No face detected in any frame.")
        sys.exit(1)
    print(f"  Landmarks extracted: {lmk.shape[0]} frames")

    # Run inference
    if args.whole_video:
        result = predict_whole(
            lmk=lmk,
            num_frames=args.num_frames,
            model=model,
            prototypes=prototypes,
            label_map=label_map,
            device=device,
        )
        print_single_result(result)
    else:
        # Default: sliding window mode
        segments = predict_sliding(
            lmk=lmk,
            fps=fps,
            num_frames=args.num_frames,
            buffer_frames=args.buffer_frames,
            stride_frames=args.stride_frames,
            model=model,
            prototypes=prototypes,
            label_map=label_map,
            device=device,
        )
        print_timeline(segments)


if __name__ == "__main__":
    main()
