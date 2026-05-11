"""
Litter Detector — Real-time littering detection using YOLOv8 + heuristic tracking.

How it works:
  1. Detects people and trash/litter objects in each frame
  2. Tracks both over time using supervision's ByteTrack
  3. Flags a "littering event" when:
       - A trash object appears close to a person AND
       - That trash object was NOT present in previous frames
         (i.e. it was just dropped, not existing litter)
  4. Saves flagged clips + annotated frames to output/

Usage:
    # Webcam
    python detector.py

    # Video file
    python detector.py --source path/to/video.mp4

    # Save output video
    python detector.py --source video.mp4 --save

    # Adjust sensitivity
    python detector.py --drop-distance 120 --min-frames 8
"""

import argparse
import time
import json
from pathlib import Path
from collections import defaultdict, deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# ── COCO class IDs that represent litter / trash items ────────────────────────
# We treat these as potential litter: bottle, cup, fork, knife, spoon,
# bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog,
# pizza, donut, cake, wine glass, can (not in COCO but added via alias)
LITTER_CLASS_IDS = {
    39,  # bottle
    41,  # cup
    42,  # fork
    43,  # knife
    44,  # spoon
    45,  # bowl
    46,  # banana
    47,  # apple
    48,  # sandwich
    49,  # orange
    50,  # broccoli
    51,  # carrot
    52,  # hot dog
    53,  # pizza
    54,  # donut
    55,  # cake
    40,  # wine glass
}
PERSON_CLASS_ID = 0


def box_center(xyxy):
    """Return (cx, cy) of a bounding box [x1,y1,x2,y2]."""
    return ((xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2)


def box_distance(box_a, box_b):
    """Euclidean distance between centers of two boxes."""
    ca = box_center(box_a)
    cb = box_center(box_b)
    return np.hypot(ca[0] - cb[0], ca[1] - cb[1])


def box_bottom_center(xyxy):
    """Return the bottom-center point (feet / drop point) of a box."""
    return ((xyxy[0] + xyxy[2]) / 2, xyxy[3])


class LitterEvent:
    def __init__(self, frame_idx, timestamp, person_box, litter_box, litter_class, frame):
        self.frame_idx = frame_idx
        self.timestamp = timestamp
        self.person_box = person_box
        self.litter_box = litter_box
        self.litter_class = litter_class
        self.thumbnail = frame.copy()

    def to_dict(self):
        return {
            "frame": self.frame_idx,
            "timestamp": self.timestamp,
            "litter_class": self.litter_class,
            "person_box": [float(x) for x in self.person_box],
            "litter_box": [float(x) for x in self.litter_box],
        }


class LitterDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        drop_distance: int = 150,      # px — max dist between person feet & litter center
        min_new_frames: int = 5,       # frames an object must be NEW before it's confirmed litter
        confidence: float = 0.35,
        device: str = "cpu",
    ):
        print(f"[LitterDetector] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.drop_distance = drop_distance
        self.min_new_frames = min_new_frames
        self.confidence = confidence
        self.device = device

        # Tracker (ByteTrack via supervision)
        self.tracker = sv.ByteTrack()

        # track_id → deque of recent boxes (for stability)
        self.litter_track_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=30))
        # track_id → frame_idx when first seen
        self.litter_first_seen: dict[int, int] = {}
        # set of track_ids already flagged as litter events
        self.flagged_ids: set[int] = set()

        self.events: list[LitterEvent] = []
        self.frame_idx = 0

        # Annotators
        self.box_ann = sv.BoxAnnotator(thickness=2)
        self.label_ann = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    def _run_model(self, frame):
        results = self.model(
            frame,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )[0]
        return sv.Detections.from_ultralytics(results)

    def _split_detections(self, detections: sv.Detections):
        """Split detections into people and potential litter."""
        if len(detections) == 0:
            return sv.Detections.empty(), sv.Detections.empty()

        class_ids = detections.class_id
        person_mask = class_ids == PERSON_CLASS_ID
        litter_mask = np.isin(class_ids, list(LITTER_CLASS_IDS))

        people = detections[person_mask]
        litter = detections[litter_mask]
        return people, litter

    def _check_for_drop(self, people: sv.Detections, litter: sv.Detections, frame):
        """
        Core heuristic:
        A litter event is triggered when a tracked litter object:
          1. Is newly appeared (seen < min_new_frames ago)
          2. Is within drop_distance of a person's feet
        """
        if len(litter) == 0 or len(people) == 0:
            return

        # Update litter tracking history & first-seen
        for i, track_id in enumerate(litter.tracker_id):
            if track_id is None:
                continue
            box = litter.xyxy[i]
            self.litter_track_history[track_id].append(box)

            if track_id not in self.litter_first_seen:
                self.litter_first_seen[track_id] = self.frame_idx

            # Skip if already flagged
            if track_id in self.flagged_ids:
                continue

            # Check age — must be new enough
            age = self.frame_idx - self.litter_first_seen[track_id]
            if age > self.min_new_frames:
                continue

            # Check distance to any person
            litter_center = box_center(box)
            for j in range(len(people)):
                person_box = people.xyxy[j]
                person_feet = box_bottom_center(person_box)
                dist = np.hypot(
                    litter_center[0] - person_feet[0],
                    litter_center[1] - person_feet[1],
                )

                if dist < self.drop_distance:
                    # 🚨 LITTER EVENT DETECTED
                    self.flagged_ids.add(track_id)
                    class_name = self.model.names[litter.class_id[i]]
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    event = LitterEvent(
                        frame_idx=self.frame_idx,
                        timestamp=timestamp,
                        person_box=person_box,
                        litter_box=box,
                        litter_class=class_name,
                        frame=frame,
                    )
                    self.events.append(event)
                    print(
                        f"[ALERT] Frame {self.frame_idx} | Littering detected! "
                        f"Object: {class_name} | Distance: {dist:.0f}px | Time: {timestamp}"
                    )
                    break

    def _annotate(self, frame, people, litter):
        """Draw boxes and labels on frame."""
        annotated = frame.copy()

        # Draw people in blue
        if len(people) > 0:
            labels_p = [f"Person #{tid}" if tid else "Person"
                        for tid in (people.tracker_id or [None]*len(people))]
            annotated = self.box_ann.annotate(
                annotated,
                detections=people,
                # color override handled below
            )
            annotated = self.label_ann.annotate(annotated, detections=people, labels=labels_p)

        # Draw litter in yellow/red
        if len(litter) > 0:
            labels_l = []
            for i, tid in enumerate(litter.tracker_id or [None]*len(litter)):
                cls = self.model.names[litter.class_id[i]]
                flagged = tid in self.flagged_ids if tid else False
                prefix = "🚨 LITTER" if flagged else cls
                labels_l.append(f"{prefix} #{tid}" if tid else prefix)
            annotated = self.box_ann.annotate(annotated, detections=litter)
            annotated = self.label_ann.annotate(annotated, detections=litter, labels=labels_l)

        # Draw event counter
        event_count = len(self.events)
        color = (0, 0, 220) if event_count > 0 else (0, 200, 0)
        cv2.putText(
            annotated,
            f"Litter Events: {event_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
        )
        cv2.putText(
            annotated,
            f"Frame: {self.frame_idx}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )
        return annotated

    def process_frame(self, frame):
        """Run detection on a single frame. Returns annotated frame."""
        self.frame_idx += 1

        detections = self._run_model(frame)

        # Update tracker
        detections = self.tracker.update_with_detections(detections)

        people, litter = self._split_detections(detections)
        self._check_for_drop(people, litter, frame)
        annotated = self._annotate(frame, people, litter)

        return annotated

    def save_results(self, output_dir: str = "output"):
        """Save event thumbnails and JSON report."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        report = []
        for i, event in enumerate(self.events):
            thumb_path = out / f"event_{i+1:03d}_frame{event.frame_idx}.jpg"
            cv2.imwrite(str(thumb_path), event.thumbnail)
            report.append(event.to_dict())
            print(f"  Saved thumbnail: {thumb_path}")

        report_path = out / "litter_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  Saved report:    {report_path}")
        print(f"\nTotal litter events detected: {len(self.events)}")


def main():
    parser = argparse.ArgumentParser(description="Real-time litter detection")
    parser.add_argument("--source", default=0,
                        help="Video source: 0 for webcam, or path to video file")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLO model path (default: yolov8n.pt)")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="Detection confidence threshold")
    parser.add_argument("--drop-distance", type=int, default=150,
                        help="Max pixel distance (person feet → litter) to flag a drop")
    parser.add_argument("--min-frames", type=int, default=5,
                        help="Max frames since first appearance to count as a fresh drop")
    parser.add_argument("--save", action="store_true",
                        help="Save annotated output video")
    parser.add_argument("--output-dir", default="output",
                        help="Directory to save results")
    parser.add_argument("--device", default="cpu",
                        help="Inference device: cpu, cuda, mps")
    args = parser.parse_args()

    # Try to parse source as int (webcam index)
    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    detector = LitterDetector(
        model_path=args.model,
        drop_distance=args.drop_distance,
        min_new_frames=args.min_frames,
        confidence=args.confidence,
        device=args.device,
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open source: {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[LitterDetector] Source: {source} | {width}x{height} @ {fps:.1f}fps")

    writer = None
    if args.save:
        out_path = Path(args.output_dir) / "annotated_output.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        print(f"[LitterDetector] Saving video to: {out_path}")

    print("[LitterDetector] Running... Press 'q' to quit.\n")

    frame_times = deque(maxlen=30)

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            print("[LitterDetector] End of stream.")
            break

        annotated = detector.process_frame(frame)

        # FPS overlay
        frame_times.append(time.perf_counter() - t0)
        live_fps = 1.0 / (sum(frame_times) / len(frame_times))
        cv2.putText(annotated, f"FPS: {live_fps:.1f}", (width - 110, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

        if writer:
            writer.write(annotated)

        cv2.imshow("Litter Detector", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[LitterDetector] Quit by user.")
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print("\n[LitterDetector] Saving results...")
    detector.save_results(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
