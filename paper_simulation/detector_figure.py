import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageChops

RUN = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight"})

rows = list(csv.DictReader(open(f"{RUN}/results.csv")))
ep = [int(r["epoch"]) for r in rows]


def col(name):
    return [float(r[name]) for r in rows]


def tight(path, pad=20):
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    x0, y0, x1, y1 = ImageChops.difference(im, bg).getbbox()
    return im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad)))


fig = plt.figure(figsize=(7.0, 5.0))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.35])
a1 = fig.add_subplot(gs[0, 0:2])
a1.plot(ep, col("train/box_loss"), color="#1f4e79", lw=1.2, label="train box")
a1.plot(ep, col("val/box_loss"), color="#1f4e79", lw=1.2, ls="--", label="val box")
a1.plot(ep, col("train/cls_loss"), color="#d08a2e", lw=1.2, label="train cls")
a1.plot(ep, col("val/cls_loss"), color="#d08a2e", lw=1.2, ls="--", label="val cls")
a1.set_xlabel("Epoch")
a1.set_ylabel("Loss")
a1.legend(frameon=False, fontsize=6.5, ncol=2)
a1.set_title("(a) Losses", fontsize=8.5)

a2 = fig.add_subplot(gs[0, 2:4])
a2.plot(ep, col("metrics/precision(B)"), color="#9a9a9a", lw=1.1, label="precision")
a2.plot(ep, col("metrics/recall(B)"), color="#5b8db8", lw=1.1, label="recall")
a2.set_xlabel("Epoch")
a2.set_ylabel("Validation value")
a2.set_ylim(0.3, 0.9)
a2.legend(frameon=False, fontsize=6.5)
a2.set_title("(b) Precision and recall", fontsize=8.5)

a3 = fig.add_subplot(gs[0, 4:6])
a3.plot(ep, col("metrics/mAP50(B)"), color="#1f4e79", lw=1.2, label="mAP@0.50")
a3.plot(ep, col("metrics/mAP50-95(B)"), color="#a93226", lw=1.2, label="mAP@0.50:0.95")
a3.set_xlabel("Epoch")
a3.set_ylabel("Validation value")
a3.set_ylim(0.1, 0.85)
a3.legend(frameon=False, fontsize=6.5)
a3.set_title("(c) Mean average precision", fontsize=8.5)
for a in (a1, a2, a3):
    a.grid(alpha=0.25, lw=0.5)

b = fig.add_subplot(gs[1, 0:3])
b.imshow(tight(f"{RUN}/BoxPR_curve.png"))
b.axis("off")
b.set_title("(d) Precision-recall curve", fontsize=8.5)
c = fig.add_subplot(gs[1, 3:6])
c.imshow(tight(f"{RUN}/confusion_matrix_normalized.png"))
c.axis("off")
c.set_title("(e) Normalised confusion matrix", fontsize=8.5)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_training.pdf", dpi=300)
fig.savefig(f"{OUT}/fig_training.png", dpi=200)
