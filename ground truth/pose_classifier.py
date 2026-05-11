"""
pose_classifier.py — Wrist-motion + pose-based littering action classifier.

This module analyses a rolling window of YOLOv8-pose keypoints to detect
littering gestures: drop, throw, kick, crouch-and-place, and side-toss.

HOW IT WORKS
─────────────
For each tracked person we keep a ring buffer of the last WINDOW_SIZE frames
of normalised keypoint positions.  On every frame we compute features from
that buffer and run them through two layers:

  1. Rule engine  — fast, interpretable, zero training data needed.
                    Catches the clearest cases immediately.
  2. LSTM scorer  — learns subtler patterns once you have labelled data.
                    Starts as a stub that always returns 0.0 until you train it.

WHAT NEEDS TO BE DONE NEXT
────────────────────────────
  [ ] COLLECT DATA
        Record 100+ short clips (2–5 s) of people:
          • Dropping litter            (positive)
          • Throwing litter            (positive)
          • Kicking litter             (positive)
          • Walking normally           (negative)
          • Bending / picking up       (negative — this is the hard one)
          • Checking phone while walking (negative)
        Label each clip: 1 = littering, 0 = not littering.

  [ ] EXTRACT SEQUENCES
        Run extract_training_sequences() on your labelled clips to build a
        dataset of (keypoint_sequence, label) pairs and save to disk.

  [ ] TRAIN THE LSTM
        Call train_lstm() with your saved dataset.
        Aim for ≥ 85 % validation accuracy before deploying.
        The model is tiny (~50 K params) so training is fast on CPU.

  [ ] TUNE RULE THRESHOLDS
        WRIST_VELOCITY_THRESH and DROP_DEPTH_THRESH are conservative defaults.
        After collecting data, plot wrist velocities for positive vs negative
        samples and tighten these numbers.

  [ ] ADD OPTICAL FLOW CONFIRMATION
        High-velocity object trajectories (tracked by ByteTrack) that match
        a ballistic arc after a detected throw are strong corroborating signal.
        See detector.py for where to hook this in.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ── Try importing torch; stub out LSTM if not available ───────────────────────
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[pose_classifier] PyTorch not found — LSTM scorer disabled. "
          "Install with: pip install torch")

# ─────────────────────────────────────────────────────────────────────────────
# COCO keypoint indices (YOLOv8-pose uses 17-point COCO skeleton)
# ─────────────────────────────────────────────────────────────────────────────
KP = {
    "nose": 0,
    "left_eye": 1, "right_eye": 2,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}

# ─────────────────────────────────────────────────────────────────────────────
# Tunable thresholds — adjust after you have real data
# ─────────────────────────────────────────────────────────────────────────────
WINDOW_SIZE        = 30    # frames of history to keep (~1 s at 30 fps)
WRIST_VEL_THRESH   = 18.0  # px/frame — peak wrist speed to trigger suspicion
DROP_DEPTH_THRESH  = 0.15  # normalised — how far wrist drops relative to torso height
THROW_EXTEND_THRESH= 0.20  # normalised arm extension ratio change for a throw
CONF_THRESH        = 0.4   # keypoint confidence below this → treat as missing
RULE_SCORE_WEIGHT  = 0.55  # blend weight for rule engine vs LSTM (0 = all LSTM)


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PoseFrame:
    """Single frame of keypoints for one person, normalised to [0,1]."""
    keypoints: np.ndarray      # shape (17, 2)  — normalised (x, y)
    confidences: np.ndarray    # shape (17,)
    person_box: np.ndarray     # xyxy in original pixel coords
    frame_idx: int


@dataclass
class ActionResult:
    """Result of classifying a person's pose sequence."""
    person_track_id: int
    score: float               # 0.0–1.0, higher = more likely littering
    action_type: str           # "drop" | "throw" | "kick" | "none"
    rule_score: float
    lstm_score: float
    triggered: bool            # score > decision threshold
    debug: dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def normalise_keypoints(raw_kps: np.ndarray, person_box: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Normalise raw pixel keypoints relative to the person bounding box.
    Returns (normalised_kps (17,2), torso_height_px).

    Normalising to the person box makes the classifier scale-invariant —
    the same gesture looks the same whether the person is near or far.
    """
    x1, y1, x2, y2 = person_box
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)

    norm = raw_kps.copy().astype(float)
    norm[:, 0] = (norm[:, 0] - x1) / w
    norm[:, 1] = (norm[:, 1] - y1) / h

    # Torso height = shoulder midpoint → hip midpoint distance in px
    ls, rs = raw_kps[KP["left_shoulder"]], raw_kps[KP["right_shoulder"]]
    lh, rh = raw_kps[KP["left_hip"]], raw_kps[KP["right_hip"]]
    shoulder_mid = (ls + rs) / 2
    hip_mid = (lh + rh) / 2
    torso_h = float(np.linalg.norm(shoulder_mid - hip_mid)) or 1.0

    return norm, torso_h


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(frames: list[PoseFrame]) -> dict:
    """
    Compute a set of scalar features from a window of pose frames.
    These feed both the rule engine and the LSTM.
    """
    if len(frames) < 3:
        return {}

    kps    = np.stack([f.keypoints for f in frames])     # (T, 17, 2)
    confs  = np.stack([f.confidences for f in frames])   # (T, 17)

    # Mask out low-confidence keypoints
    valid = confs > CONF_THRESH   # (T, 17) bool

    # ── Wrist positions ────────────────────────────────────────────────────
    lw = kps[:, KP["left_wrist"],  :]   # (T, 2)
    rw = kps[:, KP["right_wrist"], :]
    lw_valid = valid[:, KP["left_wrist"]]
    rw_valid = valid[:, KP["right_wrist"]]

    # Use the more-visible wrist; fall back to average
    wrist = np.where(
        (rw_valid & ~lw_valid)[:, None], rw,
        np.where((lw_valid & ~rw_valid)[:, None], lw, (lw + rw) / 2)
    )

    # ── Wrist velocity ─────────────────────────────────────────────────────
    wrist_vel = np.linalg.norm(np.diff(wrist, axis=0), axis=1)  # (T-1,)
    peak_wrist_vel   = float(wrist_vel.max()) if len(wrist_vel) else 0.0
    mean_wrist_vel   = float(wrist_vel.mean()) if len(wrist_vel) else 0.0

    # ── Wrist vertical drop ────────────────────────────────────────────────
    # Positive = wrist moved downward (in image coords, y increases downward)
    wrist_y_delta = float(wrist[-1, 1] - wrist[0, 1])

    # ── Hip midpoint (reference height) ───────────────────────────────────
    lhip = kps[:, KP["left_hip"],  :]
    rhip = kps[:, KP["right_hip"], :]
    hip_mid_y = ((lhip[:, 1] + rhip[:, 1]) / 2)   # (T,)

    # Wrist y relative to hip — negative means wrist above hip
    wrist_rel_hip = wrist[:, 1] - hip_mid_y        # (T,)
    wrist_min_rel_hip = float(wrist_rel_hip.min())
    wrist_max_rel_hip = float(wrist_rel_hip.max())

    # ── Arm extension ratio ────────────────────────────────────────────────
    # Ratio of (elbow→wrist dist) / (shoulder→elbow dist) — high = arm extended
    le = kps[:, KP["left_elbow"],    :]
    re = kps[:, KP["right_elbow"],   :]
    ls = kps[:, KP["left_shoulder"], :]
    rs = kps[:, KP["right_shoulder"],:]

    def arm_ext(shoulder, elbow, wrist_pts):
        ew = np.linalg.norm(wrist_pts - elbow, axis=1)
        se = np.linalg.norm(elbow - shoulder, axis=1) + 1e-6
        return ew / se

    l_ext = arm_ext(ls, le, lw)
    r_ext = arm_ext(rs, re, rw)
    ext = np.maximum(l_ext, r_ext)   # use the more extended arm
    peak_extension     = float(ext.max())
    extension_delta    = float(ext[-1] - ext[0])

    # ── Wrist velocity direction (upward vs downward component) ───────────
    vel_vec = np.diff(wrist, axis=0)   # (T-1, 2)
    downward_frames = int((vel_vec[:, 1] > 0).sum())   # y increasing = downward
    upward_frames   = int((vel_vec[:, 1] < 0).sum())

    # ── Torso stability (people don't move torso much when throwing) ───────
    torso_mid = (kps[:, KP["left_shoulder"], :] + kps[:, KP["right_shoulder"], :]) / 2
    torso_motion = float(np.linalg.norm(np.diff(torso_mid, axis=0), axis=1).mean())

    return {
        "peak_wrist_vel":     peak_wrist_vel,
        "mean_wrist_vel":     mean_wrist_vel,
        "wrist_y_delta":      wrist_y_delta,
        "wrist_rel_hip_min":  wrist_min_rel_hip,
        "wrist_rel_hip_max":  wrist_max_rel_hip,
        "peak_arm_extension": peak_extension,
        "arm_extension_delta":extension_delta,
        "downward_frames":    downward_frames,
        "upward_frames":      upward_frames,
        "torso_motion":       torso_motion,
        "window_len":         len(frames),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Rule engine
# ─────────────────────────────────────────────────────────────────────────────

def rule_engine(features: dict) -> tuple[float, str]:
    """
    Fast, interpretable rule-based scorer.
    Returns (score 0.0-1.0, action_type string).

    Each rule contributes a partial score; they accumulate and are clamped to 1.
    This means partial evidence adds up even if no single rule fires strongly.

    TODO: after collecting data, replace magic numbers with percentile thresholds
    computed from your training set.
    """
    if not features:
        return 0.0, "none"

    score = 0.0
    action = "none"

    vel  = features["peak_wrist_vel"]
    ydel = features["wrist_y_delta"]
    ext  = features["peak_arm_extension"]
    ext_d= features["arm_extension_delta"]
    wmin = features["wrist_rel_hip_min"]
    wmax = features["wrist_rel_hip_max"]
    down = features["downward_frames"]
    up   = features["upward_frames"]

    # ── Drop pattern ───────────────────────────────────────────────────────
    # Wrist moves down fast, stays low relative to hip, then bounces back up
    is_drop = (
        vel   > WRIST_VEL_THRESH * 0.7 and
        ydel  > DROP_DEPTH_THRESH * 0.5 and
        wmax  > 0.1                        # wrist went below hip at some point
    )
    if is_drop:
        score += 0.45
        action = "drop"

    # ── Throw pattern ──────────────────────────────────────────────────────
    # Fast wrist + significant arm extension + mostly downward/outward arc
    is_throw = (
        vel   > WRIST_VEL_THRESH and
        ext   > 1.1 and                    # arm extended beyond natural hang
        ext_d > THROW_EXTEND_THRESH
    )
    if is_throw:
        score += 0.50
        action = "throw"

    # ── Wrist speed bonus ──────────────────────────────────────────────────
    # Scale extra score for very fast wrist movement (strong signal regardless)
    if vel > WRIST_VEL_THRESH * 1.5:
        score += 0.15

    # ── Down-then-up arc (classic drop arc) ───────────────────────────────
    total = down + up
    if total > 4 and down > 2 and up > 2:
        ratio = min(down, up) / max(down, up)
        if ratio > 0.3:   # roughly symmetric arc
            score += 0.20
            if action == "none":
                action = "drop"

    return min(score, 1.0), action


# ─────────────────────────────────────────────────────────────────────────────
# LSTM model (stub — train before using)
# ─────────────────────────────────────────────────────────────────────────────

if TORCH_AVAILABLE:
    class LitterLSTM(nn.Module):
        """
        Lightweight LSTM that classifies a sequence of pose keypoints.

        Input:  (batch, WINDOW_SIZE, 17*2)  — flattened normalised keypoints
        Output: (batch, 1)                  — littering probability

        Architecture is intentionally small so it runs in real time on CPU.
        Upgrade to a larger model (bidirectional, more layers) once you have
        sufficient labelled data (>500 positive examples).

        INPUT FEATURES (34 per frame):
          Flattened normalised (x, y) for all 17 COCO keypoints.
          Normalisation is relative to the person bounding box so the model
          is scale- and position-invariant.

        TODO: once trained, call load_weights() here.
        """
        INPUT_SIZE  = 17 * 2   # 34 features per frame
        HIDDEN_SIZE = 64
        NUM_LAYERS  = 2
        DROPOUT     = 0.3

        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=self.INPUT_SIZE,
                hidden_size=self.HIDDEN_SIZE,
                num_layers=self.NUM_LAYERS,
                batch_first=True,
                dropout=self.DROPOUT,
            )
            self.head = nn.Sequential(
                nn.Linear(self.HIDDEN_SIZE, 32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            # x: (batch, seq_len, 34)
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])   # use last hidden state

    _lstm_model: Optional[LitterLSTM] = None

    def load_lstm(weights_path: str):
        """Load trained LSTM weights. Call this once at startup."""
        global _lstm_model
        _lstm_model = LitterLSTM()
        _lstm_model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        _lstm_model.eval()
        print(f"[pose_classifier] LSTM loaded from {weights_path}")

    def lstm_score(frames: list[PoseFrame]) -> float:
        """
        Run the LSTM on a sequence of frames.
        Returns 0.0 until weights are loaded.
        """
        if _lstm_model is None or len(frames) < WINDOW_SIZE:
            return 0.0
        seq = np.stack([f.keypoints.flatten() for f in frames[-WINDOW_SIZE:]])
        x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)   # (1, T, 34)
        with torch.no_grad():
            return float(_lstm_model(x).item())

else:
    def load_lstm(weights_path: str):
        print("[pose_classifier] PyTorch not available — cannot load LSTM.")

    def lstm_score(frames):
        return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Training data extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_training_sequences(
    video_path: str,
    label: int,
    output_path: str,
    person_track_id: int = 0,
):
    """
    Extract LSTM training sequences from a labelled video clip.

    Args:
        video_path:      Path to a short clip (2-5 s) of a littering or non-littering action.
        label:           1 = littering, 0 = not littering.
        output_path:     .npz file to append sequences to.
        person_track_id: If multiple people, which track ID to extract. 0 = first detected.

    Usage:
        # Positive example
        extract_training_sequences("clips/drop_001.mp4", 1, "data/sequences.npz")
        # Negative example
        extract_training_sequences("clips/walk_001.mp4", 0, "data/sequences.npz")

    TODO: call this for every clip in your dataset, then call train_lstm().
    """
    try:
        from ultralytics import YOLO
        import cv2
    except ImportError:
        print("ultralytics / opencv required for sequence extraction.")
        return

    model = YOLO("yolov8n-pose.pt")
    cap   = cv2.VideoCapture(video_path)
    frames_kps = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, verbose=False)[0]
        if results.keypoints is None or len(results.keypoints.data) == 0:
            continue

        idx = min(person_track_id, len(results.keypoints.data) - 1)
        kp_raw  = results.keypoints.data[idx].cpu().numpy()   # (17, 3) x,y,conf
        box_raw = results.boxes.xyxy[idx].cpu().numpy()

        kp_xy   = kp_raw[:, :2]
        kp_conf = kp_raw[:, 2]
        norm_kp, _ = normalise_keypoints(kp_xy, box_raw)

        frames_kps.append(norm_kp.flatten())   # 34 floats

    cap.release()

    if len(frames_kps) < WINDOW_SIZE:
        print(f"[extract] Clip too short ({len(frames_kps)} frames), skipping.")
        return

    # Slide a window over the clip
    sequences, labels = [], []
    for i in range(len(frames_kps) - WINDOW_SIZE + 1):
        sequences.append(np.stack(frames_kps[i:i + WINDOW_SIZE]))
        labels.append(label)

    sequences = np.array(sequences, dtype=np.float32)
    labels    = np.array(labels,    dtype=np.int64)

    # Append to existing .npz or create new
    out = Path(output_path)
    if out.exists():
        existing = np.load(str(out))
        sequences = np.concatenate([existing["sequences"], sequences])
        labels    = np.concatenate([existing["labels"],    labels])

    np.savez(str(out), sequences=sequences, labels=labels)
    print(f"[extract] Saved {len(labels)} sequences to {output_path}  "
          f"(label={label}, clip={video_path})")


def train_lstm(
    dataset_path: str = "data/sequences.npz",
    output_model:  str = "models/litter_lstm.pt",
    epochs:        int = 40,
    batch_size:    int = 32,
    val_split:     float = 0.2,
):
    """
    Train the LSTM on sequences extracted with extract_training_sequences().

    Requirements:
      - PyTorch installed
      - At least ~200 positive + 200 negative sequences (more = better)

    After training, pass output_model to load_lstm() in your detector.
    """
    if not TORCH_AVAILABLE:
        print("[train] PyTorch required. pip install torch")
        return

    import torch
    from torch.utils.data import TensorDataset, DataLoader, random_split

    data = np.load(dataset_path)
    X = torch.tensor(data["sequences"], dtype=torch.float32)
    y = torch.tensor(data["labels"],    dtype=torch.float32).unsqueeze(1)

    pos = int(y.sum()); neg = len(y) - pos
    print(f"[train] Dataset: {len(X)} samples  ({pos} positive, {neg} negative)")

    dataset = TensorDataset(X, y)
    val_n   = int(len(dataset) * val_split)
    train_n = len(dataset) - val_n
    train_ds, val_ds = random_split(dataset, [train_n, val_n])

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size)

    model     = LitterLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    best_val_acc = 0.0
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                pred  = model(xb)
                preds = (pred > 0.5).float()
                correct += (preds == yb).sum().item()
                total   += len(yb)
        val_acc = correct / max(total, 1)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            Path(output_model).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), output_model)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  val_acc={val_acc:.3f}  "
                  f"best={best_val_acc:.3f}")

    print(f"\n[train] Done. Best val accuracy: {best_val_acc:.3f}")
    print(f"  Model saved to: {output_model}")
    print(f"  Load with: load_lstm('{output_model}')")


# ─────────────────────────────────────────────────────────────────────────────
# Main classifier — used by detector.py
# ─────────────────────────────────────────────────────────────────────────────

class PoseActionClassifier:
    """
    Per-person rolling-window classifier.  One instance handles ALL tracked
    people; internally it maintains a separate frame buffer per track_id.

    Usage (in detector.py):
        classifier = PoseActionClassifier()

        # In your frame loop:
        pose_frames = build_pose_frames(...)   # see detector_pose.py
        results = classifier.update(pose_frames)
        for r in results:
            if r.triggered:
                flag_littering_event(r)
    """

    DECISION_THRESH = 0.55   # blended score above this → littering

    def __init__(self, lstm_weights: Optional[str] = None):
        self._buffers: dict[int, deque[PoseFrame]] = {}
        if lstm_weights and Path(lstm_weights).exists():
            load_lstm(lstm_weights)

    def _get_buffer(self, track_id: int) -> deque[PoseFrame]:
        if track_id not in self._buffers:
            self._buffers[track_id] = deque(maxlen=WINDOW_SIZE)
        return self._buffers[track_id]

    def update(self, pose_frames: list[tuple[int, PoseFrame]]) -> list[ActionResult]:
        """
        Process one video frame worth of pose detections.

        Args:
            pose_frames: list of (track_id, PoseFrame) — one per detected person

        Returns:
            list of ActionResult, one per person
        """
        results = []
        for track_id, pf in pose_frames:
            buf = self._get_buffer(track_id)
            buf.append(pf)

            frames = list(buf)
            feats  = extract_features(frames)
            r_score, a_type = rule_engine(feats)
            l_score = lstm_score(frames)

            # Blend: if LSTM has no weights, rule engine carries 100 %
            if _lstm_model is None:
                blended = r_score
            else:
                blended = RULE_SCORE_WEIGHT * r_score + (1 - RULE_SCORE_WEIGHT) * l_score

            results.append(ActionResult(
                person_track_id=track_id,
                score=blended,
                action_type=a_type,
                rule_score=r_score,
                lstm_score=l_score,
                triggered=blended >= self.DECISION_THRESH,
                debug=feats,
            ))

        return results

    def reset(self, track_id: int):
        """Clear buffer for a track — call when a person leaves the frame."""
        self._buffers.pop(track_id, None)
