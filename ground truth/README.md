# Litter Detector

Real-time littering detection using YOLOv8 + ByteTrack.

## How It Works

1. **Detects** people and throwable objects (bottles, bags, wrappers, etc.) in every frame
2. **Tracks** both across frames using ByteTrack so each object has a persistent ID
3. **Flags a littering event** when:
   - A trash object *newly appears* (first seen within the last N frames)
   - AND it's within a threshold pixel distance of a person's feet
4. **Saves** thumbnails + a JSON report for every detected event

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run on webcam
```bash
python detector.py
```

### 3. Run on a video file
```bash
python detector.py --source path/to/video.mp4
```

### 4. Save annotated output
```bash
python detector.py --source video.mp4 --save
```

---

## Key Parameters

| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or video path |
| `--model` | `yolov8n.pt` | YOLO model (n=fast, s/m/l/x=accurate) |
| `--confidence` | `0.35` | Detection threshold |
| `--drop-distance` | `150` | Max px from person's feet to litter center |
| `--min-frames` | `5` | Max frames since first appearance (freshness check) |
| `--save` | off | Save annotated video to output/ |
| `--device` | `cpu` | `cpu`, `cuda`, or `mps` |

**Tuning tips:**
- Increase `--drop-distance` if you're missing events (camera is far away)
- Decrease `--drop-distance` if you're getting false positives
- Use `--model yolov8s.pt` or larger for better accuracy at cost of speed

---

## Fine-Tuning on Custom Litter Data (Recommended)

The default model uses COCO classes (bottles, cups, bags, etc.) which works as a baseline,
but training on actual litter footage will significantly improve accuracy.

### Step 1: Get labelled data

Best sources:
- **Roboflow Universe** — https://universe.roboflow.com/search?q=litter
  Download directly in YOLOv8 format. Several good datasets available.
- **TACO Dataset** — http://tacodataset.org
  ~1,500 images, 60 litter categories, COCO format.
  Convert with: https://github.com/ultralytics/JSON2YOLO
- **UAVVaste** — https://github.com/UAVVaste/UAVVaste
  Drone/overhead litter — great for fixed-camera installs.
- **OpenLitterMap** — https://openlittermap.com
  Crowdsourced geotagged litter photos.

### Step 2: Organise data
```
data/
  images/
    train/   (your training images)
    val/     (your validation images)
  labels/
    train/   (YOLO .txt label files)
    val/
```

### Step 3: Create dataset.yaml
```bash
python fine_tune.py --init-yaml
# Then edit data/dataset.yaml with your class names
```

### Step 4: Train
```bash
python fine_tune.py --data data/dataset.yaml --epochs 50 --model yolov8s.pt
```

### Step 5: Use your fine-tuned model
```bash
python detector.py --model runs/litter/train/weights/best.pt
```

---

## Output

Results saved to `output/`:
- `event_001_frame123.jpg` — thumbnail of each littering event
- `litter_report.json` — full log with timestamps, frame numbers, bounding boxes
- `annotated_output.mp4` — full annotated video (if `--save` used)

---

## Limitations of Current Approach

- Uses a **heuristic** (proximity + newness), not a trained "littering action" classifier
- Works best with a **fixed camera** (objects appearing near people = likely dropped)
- Moving cameras need additional compensation (optical flow or homography)
- Night/low-light performance depends on your camera's IR capability

## Next Steps / Improvements

- [ ] Collect your own video clips of littering + non-littering and fine-tune
- [ ] Add optical flow to handle moving cameras
- [ ] Add an alert system (email / SMS / webhook) on event detection
- [ ] Integrate with a fixed camera mount for deployment
- [ ] Add a simple web dashboard to view events in real time
