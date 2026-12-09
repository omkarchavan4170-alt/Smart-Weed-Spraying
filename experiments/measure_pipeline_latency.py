import argparse
import csv
import math
import platform
import statistics
import time
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from src.coordinate_mapper import pixel_to_ground
from src.target_tracking import TargetTracker
from src.utils import ROOT

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def test_images(data_yaml):
    with open(data_yaml, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    folder = Path(d["path"]) / d["test"]
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not images:
        raise FileNotFoundError(f"No test images in {folder}")
    return images


def quantile(values, q):
    s = sorted(values)
    i = q * (len(s) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def run_frame(model, path, imgsz, conf, previous):
    t0 = time.perf_counter()
    img = cv2.imread(str(path))
    t1 = time.perf_counter()
    result = model.predict(img, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
    t2 = time.perf_counter()
    h, w = img.shape[:2]
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
        gx, gy = pixel_to_ground(xc, yc, w, h)
        detections.append({"x_center": xc, "y_center": yc, "ground_x": gx, "ground_y": gy,
                           "confidence": float(box.conf[0]),
                           "class_name": result.names[int(box.cls[0])]})
    tracker = TargetTracker()
    tracker.targets = [dict(d) for d in previous]
    tracker.update(detections)
    t3 = time.perf_counter()
    row = {"image": path.name, "detections": len(detections),
           "read_ms": 1000 * (t1 - t0),
           "preprocess_ms": result.speed["preprocess"],
           "inference_ms": result.speed["inference"],
           "postprocess_ms": result.speed["postprocess"],
           "predict_call_ms": 1000 * (t2 - t1),
           "map_track_ms": 1000 * (t3 - t2),
           "total_ms": 1000 * (t3 - t0)}
    return row, detections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "outputs/weed_train-2/weights/best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/data.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "outputs/latency"))
    a = ap.parse_args()

    if a.threads > 0:
        torch.set_num_threads(a.threads)
    threads = torch.get_num_threads()
    model = YOLO(a.model)
    images = test_images(a.data)

    previous = []
    for path in images[:a.warmup]:
        _, previous = run_frame(model, path, a.imgsz, a.conf, previous)

    rows = []
    for k in range(a.passes):
        previous = []
        for path in images:
            row, previous = run_frame(model, path, a.imgsz, a.conf, previous)
            rows.append({"pass": k + 1, **row})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out / f"latency_imgsz{a.imgsz}_threads{threads}.csv"
    with open(name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    total = [r["total_ms"] for r in rows]
    logs = [math.log(t) for t in total]
    print(f"cpu={platform.processor() or platform.machine()} threads={threads} imgsz={a.imgsz} "
          f"frames={len(total)} images={len(images)} passes={a.passes}")
    for key in ("read_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "map_track_ms", "total_ms"):
        v = [r[key] for r in rows]
        print(f"{key:15s} mean={statistics.mean(v):8.2f} median={statistics.median(v):8.2f} "
              f"p95={quantile(v, 0.95):8.2f} p99={quantile(v, 0.99):8.2f} max={max(v):8.2f}")
    print(f"lognormal_fit median_ms={math.exp(statistics.mean(logs)):.2f} sigma={statistics.stdev(logs):.3f}")
    print(f"saved {name}")


if __name__ == "__main__":
    main()
