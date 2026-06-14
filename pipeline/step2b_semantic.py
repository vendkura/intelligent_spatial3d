"""
Step 2b: 2D Semantic Extraction.

Runs YOLO-World (open-vocabulary detection) + optional SAM2 segmentation
on each input image to produce per-image semantic annotations.

Output per image: data/semantic_2d/{image_name}.json
Optional masks:   data/semantic_2d/masks/{image_name}_{det_id}.png

Usage:
    python -m pipeline.step2b_semantic --input data/input/room --output data/semantic_2d
    python -m pipeline.step2b_semantic --input data/input/room --output data/semantic_2d --prompt "chair . table . door"
"""

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from pipeline.config import (
    SEMANTIC_2D_DIR,
    DEFAULT_DETECTION_PROMPT,
    DEFAULT_CONFIDENCE_THRESHOLD,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_semantics(
    image_dir: str,
    output_dir: str,
    detection_prompt: str = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    device: str = "cuda",
    save_masks: bool = True,
    batch_size: int = 8,
) -> dict:
    """
    Run open-vocabulary detection on every image in image_dir.

    Returns summary:
    {
        "images_processed": int,
        "total_detections": int,
        "category_counts": {label: count},
        "output_dir": str,
    }
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_masks:
        (output_dir / "masks").mkdir(exist_ok=True)

    prompt = detection_prompt or DEFAULT_DETECTION_PROMPT
    classes = _parse_prompt(prompt)
    log.info("Detection classes (%d): %s", len(classes), ", ".join(classes[:8]) + ("..." if len(classes) > 8 else ""))

    image_paths = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stem != "manifest"
    ])
    log.info("Found %d images to process", len(image_paths))

    model = _load_yolo_world(classes, device)

    total_detections = 0
    category_counts: dict[str, int] = {}

    for img_path in tqdm(image_paths, desc="Extracting semantics"):
        result = _process_image(
            img_path=img_path,
            model=model,
            classes=classes,
            confidence_threshold=confidence_threshold,
            output_dir=output_dir,
            save_masks=save_masks,
        )
        total_detections += len(result["detections"])
        for det in result["detections"]:
            label = det["label"]
            category_counts[label] = category_counts.get(label, 0) + 1

    summary = {
        "images_processed": len(image_paths),
        "total_detections": total_detections,
        "category_counts": dict(sorted(category_counts.items(), key=lambda x: -x[1])),
        "output_dir": str(output_dir),
        "classes_used": classes,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Done. %d detections across %d images", total_detections, len(image_paths))
    log.info("Summary written to %s", summary_path)

    return summary


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_prompt(prompt: str) -> list[str]:
    """Split 'door . window . chair' into ['door', 'window', 'chair']."""
    return [c.strip() for c in prompt.split(".") if c.strip()]


def _load_yolo_world(classes: list[str], device: str):
    """Load YOLO-World model and set custom classes."""
    from ultralytics import YOLO

    log.info("Loading YOLO-World model (yolov8x-worldv2)...")
    model = YOLO("yolov8x-worldv2.pt")   # auto-downloads on first run
    model.set_classes(classes)
    log.info("YOLO-World ready on %s", device)
    return model


def _process_image(
    img_path: Path,
    model,
    classes: list[str],
    confidence_threshold: float,
    output_dir: Path,
    save_masks: bool,
) -> dict:
    """Run detection on a single image and write its annotation JSON."""
    img = cv2.imread(str(img_path))
    if img is None:
        log.warning("Could not read %s, skipping", img_path.name)
        return {"image_name": img_path.name, "detections": []}

    h, w = img.shape[:2]

    # Run inference
    results = model(img_path, verbose=False, conf=confidence_threshold)
    result = results[0]

    detections = []
    det_idx = 0

    if result.boxes is not None and len(result.boxes) > 0:
        boxes   = result.boxes.xyxy.cpu().numpy()    # (N, 4) x1y1x2y2
        confs   = result.boxes.conf.cpu().numpy()    # (N,)
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)  # (N,)

        # Merge overlapping same-class detections
        keep = _nms_same_class(boxes, confs, cls_ids, iou_threshold=0.7)

        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            conf = float(confs[i])
            label = classes[cls_ids[i]] if cls_ids[i] < len(classes) else "unknown"
            det_id = f"det_{det_idx:03d}"
            det_idx += 1

            cx = float((x1 + x2) / 2)
            cy = float((y1 + y2) / 2)

            det = {
                "id": det_id,
                "label": label,
                "confidence": round(conf, 4),
                "bbox": [round(float(x1), 1), round(float(y1), 1),
                         round(float(x2), 1), round(float(y2), 1)],
                "centroid_2d": [round(cx, 1), round(cy, 1)],
                "mask_rle": None,   # SAM2 not integrated yet — centroid is sufficient for fusion
            }
            detections.append(det)

            if save_masks:
                _save_bbox_mask(img, x1, y1, x2, y2, output_dir / "masks" / f"{img_path.stem}_{det_id}.png")

    annotation = {
        "image_name": img_path.name,
        "width": w,
        "height": h,
        "detections": detections,
    }

    out_json = output_dir / f"{img_path.stem}.json"
    out_json.write_text(json.dumps(annotation, indent=2))

    return annotation


def _nms_same_class(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.7,
) -> list[int]:
    """
    Non-maximum suppression applied per class.
    Returns indices of kept detections.
    """
    if len(boxes) == 0:
        return []

    keep = []
    for cls in np.unique(class_ids):
        idx = np.where(class_ids == cls)[0]
        cls_boxes = boxes[idx]
        cls_scores = scores[idx]

        order = cls_scores.argsort()[::-1]
        suppressed = set()

        for i_pos, i in enumerate(order):
            if i in suppressed:
                continue
            keep.append(int(idx[i]))
            for j in order[i_pos + 1:]:
                if j in suppressed:
                    continue
                if _iou(cls_boxes[i], cls_boxes[j]) > iou_threshold:
                    suppressed.add(j)

    return keep


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _save_bbox_mask(
    img: np.ndarray,
    x1: float, y1: float, x2: float, y2: float,
    out_path: Path,
) -> None:
    """Save a tight crop of the detected bounding box as a mask PNG."""
    h, w = img.shape[:2]
    x1i, y1i = max(0, int(x1)), max(0, int(y1))
    x2i, y2i = min(w, int(x2)), min(h, int(y2))
    crop = img[y1i:y2i, x1i:x2i]
    if crop.size > 0:
        cv2.imwrite(str(out_path), crop)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="Step 2b: 2D Semantic Extraction")
    parser.add_argument("--input",  required=True, help="Directory of preprocessed images")
    parser.add_argument("--output", default=str(SEMANTIC_2D_DIR), help="Output directory")
    parser.add_argument("--prompt", default=None, help="Detection prompt: 'door . chair . table'")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--no-masks", action="store_true", help="Skip saving mask crops")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    summary = extract_semantics(
        image_dir=args.input,
        output_dir=args.output,
        detection_prompt=args.prompt,
        confidence_threshold=args.confidence,
        device=args.device,
        save_masks=not args.no_masks,
    )

    print(f"\nDone.")
    print(f"  Images processed : {summary['images_processed']}")
    print(f"  Total detections : {summary['total_detections']}")
    print(f"  Top categories   :")
    for label, count in list(summary["category_counts"].items())[:8]:
        print(f"    {label:<20} {count}")
