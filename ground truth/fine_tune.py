"""
fine_tune.py — Fine-tune YOLOv8 on a custom litter/trash dataset.

This script is for AFTER you've collected + labelled your own data
(or downloaded one of the recommended datasets below).

─── Recommended Public Datasets ───────────────────────────────────────────────

1. Roboflow Universe — "Litter Detection" collections
   https://universe.roboflow.com/search?q=litter
   Several pre-labelled datasets, download in YOLOv8 format directly.

2. TACO (Trash Annotations in Context)
   http://tacodataset.org  |  GitHub: pedropro/TACO
   ~1,500 images, 60 litter categories, COCO format.
   Convert to YOLO with: https://github.com/ultralytics/JSON2YOLO

3. OpenLitterMap
   https://openlittermap.com  (crowdsourced, geotagged litter images)
   Download via their API; needs manual conversion to YOLO format.

4. UAVVaste
   https://github.com/UAVVaste/UAVVaste
   Drone-view litter — good for outdoor / street scenarios.

─── Dataset Format Expected ────────────────────────────────────────────────────

data/
  images/
    train/   *.jpg / *.png
    val/     *.jpg / *.png
  labels/
    train/   *.txt  (YOLO format: class cx cy w h — all normalised 0-1)
    val/     *.txt

data/dataset.yaml  (see template below — edit class names to match your data)

─── Usage ──────────────────────────────────────────────────────────────────────

    python fine_tune.py --data data/dataset.yaml --epochs 50 --model yolov8s.pt

"""

import argparse
from pathlib import Path
from ultralytics import YOLO

DATASET_YAML_TEMPLATE = """
# dataset.yaml — edit paths and class names to match your dataset
path: ./data          # root dir
train: images/train
val:   images/val

# Number of classes
nc: 5

# Class names — customise!
names:
  0: bottle
  1: plastic_bag
  2: wrapper
  3: can
  4: cigarette_butt
"""


def create_dataset_yaml_if_missing(data_dir: str):
    """Write a template dataset.yaml if one doesn't exist."""
    yaml_path = Path(data_dir) / "dataset.yaml"
    if not yaml_path.exists():
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.write_text(DATASET_YAML_TEMPLATE.strip())
        print(f"[fine_tune] Created template dataset.yaml at: {yaml_path}")
        print("  → Edit it with your actual class names and paths before training.")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for litter detection")
    parser.add_argument("--data", default="data/dataset.yaml",
                        help="Path to dataset YAML file")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="Base model: yolov8n.pt (fast) → yolov8x.pt (accurate)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu",
                        help="cpu | cuda | mps")
    parser.add_argument("--project", default="runs/litter",
                        help="Output directory for training runs")
    parser.add_argument("--name", default="train",
                        help="Run name (subfolder in project)")
    parser.add_argument("--init-yaml", action="store_true",
                        help="Just create a template dataset.yaml and exit")
    args = parser.parse_args()

    if args.init_yaml:
        create_dataset_yaml_if_missing(Path(args.data).parent)
        return

    yaml_path = Path(args.data)
    if not yaml_path.exists():
        print(f"[ERROR] dataset.yaml not found at: {yaml_path}")
        print("  Run with --init-yaml to create a template, then fill it in.")
        return

    print(f"[fine_tune] Loading base model: {args.model}")
    model = YOLO(args.model)

    print(f"[fine_tune] Starting training for {args.epochs} epochs...")
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        # Augmentations — helpful for outdoor/varied lighting
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.1,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    best_model = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\n[fine_tune] Training complete.")
    print(f"  Best model saved to: {best_model}")
    print(f"\n  Use it in detector.py with: --model {best_model}")

    # Quick validation
    print("\n[fine_tune] Running validation on best model...")
    best = YOLO(str(best_model))
    metrics = best.val(data=str(yaml_path), device=args.device)
    print(f"  mAP50:    {metrics.box.map50:.3f}")
    print(f"  mAP50-95: {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
