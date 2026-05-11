"""
detector_pose.py — Litter detection via hold-then-drop state machine.

LOGIC:
──────
Each tracked litter object goes through a state machine:

  UNATTENDED  →  (wrist keypoint within HAND_RADIUS of object)  →  HELD
  HELD        →  (wrist still close)                            →  HELD
  HELD        →  (wrist no longer close)                        →  DROPPED
  DROPPED     →  (person bbox disappears from frame entirely)   →  ✅ CONFIRMED
  DROPPED     →  (wrist comes close again)                      →  HELD (picked back up)

"In hand"   = a wrist keypoint is within HAND_RADIUS px of the object bbox center.
"Left frame" = the holder's track ID is absent for PERSON_GONE_TTL consecutive frames.

TUNABLE CONSTANTS (top of file):
  HAND_RADIUS      — increase if misses holds, decrease to reduce false holds
  CONFIRM_FRAMES   — frames object must stay unattended before event fires
  PERSON_GONE_TTL  — grace frames before we treat a missing track as "left"
"""

import argparse
import time
import json
from collections import deque, defaultdict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# ─────────────────────────────────────────────────────────────────────────────
# Tunable constants
# ─────────────────────────────────────────────────────────────────────────────
LITTER_CLASS_IDS = {39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}

HAND_RADIUS      = 120   # px  — wrist→object distance to count as "held"
CONFIRM_FRAMES   = 15    # frames object must stay unattended before event fires
PERSON_GONE_TTL  = 45    # grace frames before absent track counts as "left frame"

POSE_CONF        = 0.45  # min keypoint confidence
DETECT_CONF      = 0.35  # object detection confidence

# COCO keypoint indices
KP_L_WRIST  = 9
KP_R_WRIST  = 10

SKELETON = [
    (5,6),(5,7),(6,8),(7,9),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(12,14),(13,15),(14,16),
]

# ─────────────────────────────────────────────────────────────────────────────
# State machine enum
# ─────────────────────────────────────────────────────────────────────────────

class ItemState(Enum):
    UNATTENDED = auto()
    HELD       = auto()
    DROPPED    = auto()
    CONFIRMED  = auto()

STATE_COLORS = {
    ItemState.UNATTENDED: (120, 120, 120),
    ItemState.HELD:       (0,   210, 255),
    ItemState.DROPPED:    (0,   100, 255),
    ItemState.CONFIRMED:  (0,   0,   220),
}

# ─────────────────────────────────────────────────────────────────────────────
# Per-object tracking record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrackedItem:
    obj_track_id:    int
    obj_class:       str
    state:           ItemState = ItemState.UNATTENDED
    holder_id:       Optional[int]       = None
    holder_box:      Optional[np.ndarray]= None
    drop_frame:      Optional[np.ndarray]= None
    drop_frame_idx:  int                 = 0
    grounded_frames:   int                 = 0
    person_gone_since: Optional[int]      = None

# ─────────────────────────────────────────────────────────────────────────────
# Event record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LitterEvent:
    frame_idx:    int
    timestamp:    str
    obj_class:    str
    obj_track_id: int
    holder_id:    Optional[int]
    person_box:   Optional[list]
    obj_box:      Optional[list]
    thumbnail:    np.ndarray

    def to_dict(self):
        return {
            "frame":        self.frame_idx,
            "timestamp":    self.timestamp,
            "object":       self.obj_class,
            "obj_track":    self.obj_track_id,
            "person_track": self.holder_id,
            "person_box":   self.person_box,
            "obj_box":      self.obj_box,
        }

# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def box_center(xyxy):
    return np.array([(xyxy[0]+xyxy[2])/2, (xyxy[1]+xyxy[3])/2])

def wrist_near_object(kps_xy, kps_conf, obj_center, radius):
    """True if either wrist keypoint is within radius px of obj_center."""
    for idx in (KP_L_WRIST, KP_R_WRIST):
        if kps_conf[idx] > POSE_CONF:
            d = float(np.linalg.norm(kps_xy[idx] - np.asarray(obj_center, float)))
            if d < radius:
                return True
    return False

# ─────────────────────────────────────────────────────────────────────────────
# Main detector class
# ─────────────────────────────────────────────────────────────────────────────

class HoldDropDetector:
    """
    Tracks litter objects frame-by-frame through a hold→drop→confirm pipeline.
    """

    def __init__(
        self,
        pose_model:   str  = "yolov8n-pose.pt",
        object_model: str  = "yolov8n.pt",
        device:       str  = "cuda",
        show_pose:    bool = False,
        debug:        bool = False,
    ):
        print(f"[HoldDropDetector] Pose model:   {pose_model}")
        self.pose_model   = YOLO(pose_model)
        print(f"[HoldDropDetector] Object model: {object_model}")
        self.object_model = YOLO(object_model)

        self.tracker_person = sv.ByteTrack()
        self.tracker_obj    = sv.ByteTrack()

        self.device    = device
        self.show_pose = show_pose
        self.debug     = debug

        self.items:     dict[int, TrackedItem] = {}   # obj_track_id → TrackedItem
        self.events:    list[LitterEvent]      = []
        self.frame_idx: int                    = 0

        self.wrist_trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=25))

    # ── Detection ─────────────────────────────────────────────────────────────

    def _detect(self, frame):
        """Run both models, return tracked detections."""
        # Pose model → people
        pose_result  = self.pose_model(frame, conf=POSE_CONF,   device=self.device, verbose=False)[0]
        person_dets  = sv.Detections.from_ultralytics(pose_result)
        if len(person_dets):
            person_dets = self.tracker_person.update_with_detections(person_dets)

        # Object model → litter
        obj_result   = self.object_model(frame, conf=DETECT_CONF, device=self.device, verbose=False)[0]
        obj_dets     = sv.Detections.from_ultralytics(obj_result)
        if len(obj_dets):
            mask     = np.isin(obj_dets.class_id, list(LITTER_CLASS_IDS))
            obj_dets = obj_dets[mask]
        if len(obj_dets):
            obj_dets = self.tracker_obj.update_with_detections(obj_dets)

        return pose_result, person_dets, obj_dets

    def _parse_people(self, pose_result, person_dets):
        """
        Returns dict: {track_id: (box_xyxy, kps_xy(17,2), kps_conf(17,))}
        """
        people = {}
        if pose_result.keypoints is None or len(person_dets) == 0:
            return people

        kps_data = pose_result.keypoints.data.cpu().numpy()   # (N, 17, 3)
        n = min(len(person_dets), len(kps_data))

        for i in range(n):
            tid = person_dets.tracker_id[i] if person_dets.tracker_id is not None else i
            if tid is None:
                continue
            tid      = int(tid)
            box      = person_dets.xyxy[i]
            kps_xy   = kps_data[i, :, :2]
            kps_conf = kps_data[i, :, 2]
            people[tid] = (box, kps_xy, kps_conf)

            # Update wrist trail for visualisation
            for wi in (KP_L_WRIST, KP_R_WRIST):
                if kps_conf[wi] > POSE_CONF:
                    self.wrist_trails[tid].append(
                        (float(kps_xy[wi, 0]), float(kps_xy[wi, 1]))
                    )
        return people

    # ── State machine ─────────────────────────────────────────────────────────

    def _update(self, people, obj_dets, frame):
        current_person_ids = set(people.keys())

        # Register new objects
        for i in range(len(obj_dets)):
            tid = obj_dets.tracker_id[i] if obj_dets.tracker_id is not None else None
            if tid is None: continue
            tid = int(tid)
            if tid not in self.items:
                cls = self.object_model.names[obj_dets.class_id[i]]
                self.items[tid] = TrackedItem(obj_track_id=tid, obj_class=cls)

        # Build obj_id → box lookup
        obj_lookup = {}
        for i in range(len(obj_dets)):
            tid = obj_dets.tracker_id[i] if obj_dets.tracker_id is not None else None
            if tid is not None:
                obj_lookup[int(tid)] = obj_dets.xyxy[i]

        for obj_tid, item in list(self.items.items()):
            if item.state == ItemState.CONFIRMED:
                continue

            obj_box = obj_lookup.get(obj_tid)
            if obj_box is None:
                continue   # not visible this frame, ByteTrack handles gaps

            obj_center = box_center(obj_box)
            item.last_obj_center = (float(obj_center[0]), float(obj_center[1]))

            # Find if any person is holding this object (wrist proximity only)
            holder_id  = None
            holder_box = None
            for pid, (pbox, kps_xy, kps_conf) in people.items():
                if wrist_near_object(kps_xy, kps_conf, obj_center, HAND_RADIUS):
                    holder_id  = pid
                    holder_box = pbox
                    break

            # ── Transitions ───────────────────────────────────────────────────

            if item.state == ItemState.UNATTENDED:
                if holder_id is not None:
                    item.state     = ItemState.HELD
                    item.holder_id = holder_id
                    item.holder_box= holder_box
                    if self.debug:
                        print(f"  Obj#{obj_tid} ({item.obj_class}) UNATTENDED → HELD by P#{holder_id}")

            elif item.state == ItemState.HELD:
                if holder_id is not None:
                    # Still held — refresh holder info
                    item.holder_id  = holder_id
                    item.holder_box = holder_box
                    item.grounded_frames = 0
                else:
                    # Just released
                    item.state           = ItemState.DROPPED
                    item.grounded_frames = 1
                    item.drop_frame      = frame.copy()
                    item.drop_frame_idx  = self.frame_idx
                    item.person_gone_since = None
                    if self.debug:
                        print(f"  Obj#{obj_tid} ({item.obj_class}) HELD → DROPPED (P#{item.holder_id})")

            elif item.state == ItemState.DROPPED:
                # Did someone pick it back up?
                if holder_id is not None:
                    item.state           = ItemState.HELD
                    item.holder_id       = holder_id
                    item.holder_box      = holder_box
                    item.grounded_frames = 0
                    if self.debug:
                        print(f"  Obj#{obj_tid} picked up again by P#{holder_id}")
                    continue

                item.grounded_frames += 1

                # "Person left" = their bbox is gone from the frame entirely
                person_in_frame = item.holder_id in current_person_ids
                if person_in_frame:
                    # Still visible — reset the gone counter, not left yet
                    item.person_gone_since = None
                else:
                    # Track disappeared — start / advance grace counter
                    if item.person_gone_since is None:
                        item.person_gone_since = self.frame_idx
                    frames_gone = self.frame_idx - item.person_gone_since
                    if frames_gone >= PERSON_GONE_TTL and item.grounded_frames >= CONFIRM_FRAMES:
                        self._fire_event(item, obj_box, frame)
                        item.state = ItemState.CONFIRMED

    def _fire_event(self, item: TrackedItem, obj_box, frame):
        ev = LitterEvent(
            frame_idx   = self.frame_idx,
            timestamp   = datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            obj_class   = item.obj_class,
            obj_track_id= item.obj_track_id,
            holder_id   = item.holder_id,
            person_box  = [float(x) for x in item.holder_box] if item.holder_box is not None else None,
            obj_box     = [float(x) for x in obj_box],
            thumbnail   = item.drop_frame if item.drop_frame is not None else frame.copy(),
        )
        self.events.append(ev)
        print(
            f"[🚨 LITTER] Frame {self.frame_idx}  "
            f"{item.obj_class} (obj#{item.obj_track_id})  "
            f"dropped by Person#{item.holder_id}  "
            f"{ev.timestamp}"
        )

    # ── Annotation ────────────────────────────────────────────────────────────

    def _annotate(self, frame, people, obj_dets):
        out = frame.copy()
        h, w = out.shape[:2]

        # Skeletons + wrist trails
        if self.show_pose:
            for pid, (pbox, kps_xy, kps_conf) in people.items():
                holding = any(
                    it.holder_id == pid and it.state == ItemState.HELD
                    for it in self.items.values()
                )
                sc = (0, 80, 255) if holding else (0, 210, 120)
                for a, b in SKELETON:
                    if kps_conf[a] > POSE_CONF and kps_conf[b] > POSE_CONF:
                        cv2.line(out,
                                 (int(kps_xy[a,0]), int(kps_xy[a,1])),
                                 (int(kps_xy[b,0]), int(kps_xy[b,1])), sc, 2)
                for i in range(17):
                    if kps_conf[i] > POSE_CONF:
                        cv2.circle(out, (int(kps_xy[i,0]), int(kps_xy[i,1])), 4, sc, -1)

            for tid, trail in self.wrist_trails.items():
                pts = list(trail)
                for i in range(1, len(pts)):
                    a = i / len(pts)
                    cv2.line(out,
                             (int(pts[i-1][0]), int(pts[i-1][1])),
                             (int(pts[i][0]),   int(pts[i][1])),
                             (0, int(180*a), int(255*a)), 2)

        # Person bboxes
        for pid, (pbox, _, _) in people.items():
            b = pbox.astype(int)
            holding = any(
                it.holder_id == pid and it.state == ItemState.HELD
                for it in self.items.values()
            )
            c = (0, 80, 255) if holding else (180, 180, 180)
            cv2.rectangle(out, (b[0],b[1]), (b[2],b[3]), c, 2)
            cv2.putText(out, f"P#{pid}" + (" [HOLDING]" if holding else ""),
                        (b[0], b[1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

        # Object bboxes
        for i in range(len(obj_dets)):
            tid = obj_dets.tracker_id[i] if obj_dets.tracker_id is not None else None
            if tid is None: continue
            tid  = int(tid)
            box  = obj_dets.xyxy[i].astype(int)
            item = self.items.get(tid)
            st   = item.state if item else ItemState.UNATTENDED
            c    = STATE_COLORS[st]
            cls  = self.object_model.names[obj_dets.class_id[i]]
            lbl  = f"{cls}#{tid} [{st.name}"
            if item and st == ItemState.DROPPED:
                lbl += f" {item.grounded_frames}f"
            lbl += "]"
            cv2.rectangle(out, (box[0],box[1]), (box[2],box[3]), c, 2)
            cv2.putText(out, lbl, (box[0], box[1]-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

        # Debug overlay
        if self.debug:
            y = 90
            for tid, item in self.items.items():
                if item.state == ItemState.CONFIRMED: continue
                cv2.putText(out,
                    f"Obj#{tid} {item.obj_class} | {item.state.name} | "
                    f"P#{item.holder_id} | grnd={item.grounded_frames}",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,220,60), 1)
                y += 18

        # HUD
        n = len(self.events)
        cv2.putText(out, f"Litter Events: {n}", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0,60,220) if n > 0 else (40,200,40), 2)
        cv2.putText(out, f"Frame: {self.frame_idx}", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,160,160), 1)

        if n > 0 and self.events[-1].frame_idx >= self.frame_idx - 30:
            cv2.rectangle(out, (0,0), (w,h), (0,0,200), 6)
            cv2.putText(out, f"LITTERING — {self.events[-1].obj_class}",
                        (w//2-180, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,60,255), 2)

        return out

    # ── Main ──────────────────────────────────────────────────────────────────

    def process_frame(self, frame):
        self.frame_idx += 1
        pose_result, person_dets, obj_dets = self._detect(frame)
        people = self._parse_people(pose_result, person_dets)
        self._update(people, obj_dets, frame)
        return self._annotate(frame, people, obj_dets)

    def save_results(self, output_dir="output"):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report = []
        for i, ev in enumerate(self.events):
            p = out / f"litter_{i+1:03d}_f{ev.frame_idx}_{ev.obj_class}.jpg"
            cv2.imwrite(str(p), ev.thumbnail)
            report.append(ev.to_dict())
        rpath = out / "litter_report.json"
        with open(rpath, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n[HoldDropDetector] {len(self.events)} events saved → {out}/")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source",       default=0)
    p.add_argument("--pose-model",   default="yolov8n-pose.pt")
    p.add_argument("--object-model", default="yolov8n.pt")
    p.add_argument("--device",       default="cuda")
    p.add_argument("--save",         action="store_true")
    p.add_argument("--show-pose",    action="store_true")
    p.add_argument("--debug",        action="store_true")
    p.add_argument("--output-dir",   default="output")
    args = p.parse_args()

    source = args.source
    try: source = int(source)
    except: pass

    detector = HoldDropDetector(
        pose_model=args.pose_model,
        object_model=args.object_model,
        device=args.device,
        show_pose=args.show_pose,
        debug=args.debug,
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}"); return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[HoldDropDetector] {width}x{height} @ {fps:.1f}fps")
    print("Press 'q' to quit, 'p' to toggle skeleton\n")

    writer    = None
    show_pose = args.show_pose
    ftimes    = deque(maxlen=30)

    if args.save:
        vp = Path(args.output_dir) / "output.mp4"
        vp.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret: break

        detector.show_pose = show_pose
        annotated = detector.process_frame(frame)

        dt = time.perf_counter() - t0
        ftimes.append(dt)
        live_fps = 1.0 / (sum(ftimes) / len(ftimes))
        cv2.putText(annotated, f"FPS {live_fps:.1f}",
                    (width-100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160,160,160), 2)

        if writer: writer.write(annotated)
        cv2.imshow("Litter Detector", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"): break
        elif key == ord("p"):
            show_pose = not show_pose
            print(f"  Skeleton: {'ON' if show_pose else 'OFF'}")

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    detector.save_results(args.output_dir)

if __name__ == "__main__":
    main()
