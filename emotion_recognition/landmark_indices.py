"""
Emotion-relevant MediaPipe FaceMesh landmark indices.

Full mesh has 468 landmarks; most of them (forehead, temples, ears) carry
no emotion signal. We keep only the regions that correspond to FACS Action
Units actually used for the six CREMA-D emotions:

  Angry    — AU4 (brow lowerer), AU5 (lid raise), AU7 (lid tightener),
              AU23 (lip tightener), AU24 (lip pressor)
  Disgusted — AU9 (nose wrinkle), AU15 (lip corner depress), AU16,
               AU17 (chin raise), AU25/26
  Fearful  — AU1+2 (inner+outer brow raise), AU4, AU5, AU7,
              AU20 (lip stretch), AU26 (jaw drop)
  Happy    — AU6 (cheek raise), AU12 (lip corner pull)
  Neutral  — flat baseline across all regions
  Sad      — AU1 (inner brow raise), AU4, AU15, AU17

Kept regions:
  - Left + right eyebrows          (AU 1, 2, 4)
  - Left + right eye contours      (AU 5, 6, 7, 43)
  - Nose tip + wings               (AU 9, normalization reference)
  - Outer + inner lip contour      (AU 10, 12, 15, 16, 20, 23, 24, 25)
  - Jaw / chin outline             (AU 17, 26, 27)
  - Cheeks                         (AU 6)

Result: ~145 landmarks  →  435-D input  (vs 1 404-D for all 468 landmarks)
"""

import numpy as np

_RAW: list[int] = [
    # ── Normalization anchors (centering + IOD scale) ──────────────────────
    1,    # nose tip
    33,   # right eye inner corner  (right from subject's view)
    263,  # left  eye inner corner

    # ── Left eyebrow (AU 1, 2, 4) ─────────────────────────────────────────
    46, 53, 52, 65, 55, 70, 63, 105, 66, 107,

    # ── Right eyebrow (AU 1, 2, 4) ────────────────────────────────────────
    276, 283, 282, 295, 285, 300, 293, 334, 296, 336,

    # ── Left eye contour (AU 5, 7, 43) ────────────────────────────────────
    33, 246, 161, 160, 159, 158, 157, 173, 133,
    155, 154, 153, 145, 144, 163, 7,

    # ── Right eye contour (AU 5, 7, 43) ───────────────────────────────────
    362, 466, 388, 387, 386, 385, 384, 398, 263,
    373, 374, 380, 381, 382, 249,

    # ── Nose tip, bridge, wings (AU 9 — nose wrinkle for disgust) ─────────
    1, 2, 4, 5, 6, 195, 197,
    48, 115, 220, 237,           # left nostril / wing
    278, 344, 440, 457,          # right nostril / wing

    # ── Outer lip (AU 10, 12, 15, 20, 25) ────────────────────────────────
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,

    # ── Inner lip (AU 23, 24, 25, 26) ────────────────────────────────────
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,

    # ── Jaw / chin outline (AU 17, 26, 27) ───────────────────────────────
    152, 377, 400, 378, 379, 365, 397, 288, 361, 323,
    454, 356, 389, 251, 284, 332, 297, 338, 10,
    109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172,

    # ── Cheeks (AU 6 — cheek raise for happiness) ────────────────────────
    116, 123, 147, 213, 192, 214,   # left cheek
    345, 352, 376, 433, 416, 434,   # right cheek
]

# Deduplicate and sort so the array is deterministic
_SORTED: list[int] = sorted(set(_RAW))

# Public array — use this to index into a (T, 468, 3) landmark array
EMOTION_LANDMARK_INDICES: np.ndarray = np.array(_SORTED, dtype=np.int32)

# Total number of kept landmarks
NUM_LANDMARKS: int = len(_SORTED)          # ≈ 145

# Input dimensionality for the model (each landmark has x, y, z)
INPUT_DIM: int = NUM_LANDMARKS * 3         # ≈ 435

# ── Positions of normalization anchors in the FILTERED array ──────────────
# After indexing lmk[:, EMOTION_LANDMARK_INDICES, :], the three anchor
# landmarks sit at these positions instead of their original MediaPipe IDs.
NOSE_TIP_IDX:  int = _SORTED.index(1)
RIGHT_EYE_IDX: int = _SORTED.index(33)
LEFT_EYE_IDX:  int = _SORTED.index(263)
