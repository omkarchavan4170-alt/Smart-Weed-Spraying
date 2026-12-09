import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "savefig.bbox": "tight"})
NAVY, BLUE, LBLUE, ORANGE, LORANGE, GRAY, LGRAY = "#1f3a5f", "#3e6e9e", "#e1eaf4", "#c8701e", "#fbebdb", "#5f6b7a", "#f0f2f5"


def box(ax, x, y, w, h, t, fc=LBLUE, ec=NAVY, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.15)


def arrow(ax, a, b, c=NAVY):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1, mutation_scale=9))


def pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.1))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.add_patch(Rectangle((0.05, 0.25), 7.55, 3.5, fc="none", ec=GRAY, ls="--", lw=0.8))
    ax.text(0.2, 3.5, "Per frame", fontsize=8, color=GRAY, style="italic")
    ax.add_patch(Rectangle((7.85, 0.25), 6.1, 3.5, fc="none", ec=GRAY, ls="--", lw=0.8))
    ax.text(8.0, 3.5, "Per target and per nozzle lane", fontsize=8, color=GRAY, style="italic")
    y, h = 1.35, 1.3
    items = [(0.25, 1.35, "Camera\nframe"), (1.9, 1.5, "YOLOv8n\ndetection"), (3.7, 1.5, "Ground\nmapping"),
             (5.5, 1.95, "Tracking and\ndeduplication")]
    for x, w, t in items:
        box(ax, x, y, w, h, t)
    for (x1, w1, _), (x2, _, _) in zip(items[:-1], items[1:]):
        arrow(ax, (x1 + w1, y + h / 2), (x2, y + h / 2))
    box(ax, 8.05, y, 1.9, h, "Spray-window\nplanner", fc=LORANGE, ec=ORANGE)
    arrow(ax, (7.4, y + h / 2), (8.05, y + h / 2))
    box(ax, 10.3, y, 1.7, h, "Lane\ndispatcher", fc=LORANGE, ec=ORANGE)
    arrow(ax, (9.95, y + h / 2), (10.3, y + h / 2))
    for i, yy in enumerate([2.75, 2.0, 1.25, 0.5]):
        lab = "valve $K$" if i == 3 else f"valve {i + 1}"
        box(ax, 12.45, yy, 1.35, 0.55, lab, fc=LGRAY, ec=GRAY, fs=7.5)
        arrow(ax, (12.0, y + h / 2), (12.45, yy + 0.27), c=GRAY)
    fig.savefig(f"{OUT}/fig_pipeline.pdf")
    fig.savefig(f"{OUT}/fig_pipeline.png", dpi=200)
    plt.close(fig)


def timing():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 3.6), gridspec_kw={"height_ratios": [1.05, 1]})
    a1.set_xlim(-0.3, 10.3)
    a1.set_ylim(0, 3)
    a1.axis("off")
    a1.add_patch(Rectangle((0, 0.5), 10, 1.6, fc="#eef3ea", ec="none"))
    a1.add_patch(Rectangle((6.6, 0.5), 1.6, 1.6, fc="#d9e6f2", ec=BLUE, lw=0.8, ls="--"))
    a1.text(7.4, 2.3, "camera field of view", ha="center", fontsize=8, color=BLUE)
    a1.plot([1.6, 1.6], [0.35, 2.35], color=NAVY, lw=2)
    a1.text(1.45, 1.3, "nozzle\nboom", ha="right", va="center", fontsize=8, color=NAVY)
    a1.add_patch(Circle((7.0, 1.3), 0.13, fc="#3c7a3c", ec="none"))
    a1.text(7.0, 0.85, "weed", ha="center", fontsize=8)
    a1.annotate("", xy=(1.6, 0.25), xytext=(7.0, 0.25), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=0.9))
    a1.text(4.3, 0.02, "camera-to-nozzle distance $D$", ha="center", fontsize=8, color=GRAY)
    a1.annotate("", xy=(0.3, 2.7), xytext=(3.0, 2.7), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1))
    a1.text(3.15, 2.7, "travel direction, speed $v$ (ground moves toward the boom)", va="center", fontsize=8)

    a2.set_xlim(-0.3, 10.3)
    a2.set_ylim(0, 2.6)
    a2.axis("off")
    a2.annotate("", xy=(10.2, 0.8), xytext=(0, 0.8), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
    a2.text(10.2, 0.5, "time", ha="right", fontsize=8)
    ev = [(0.3, "$t_{cam}$"), (0.9, "$t_{cap}$"), (3.6, "$t_{ready}$"), (6.3, "$t_{cmd}$"), (7.2, "$t_{arr}$")]
    for x, lab in ev:
        a2.plot([x, x], [0.7, 0.9], color=INK, lw=0.9)
        a2.text(x, 0.4, lab, ha="center", fontsize=9)
    a2.add_patch(Rectangle((0.3, 1.05), 0.6, 0.35, fc=LGRAY, ec=GRAY, lw=0.8))
    a2.text(0.6, 1.55, "frame wait", ha="center", fontsize=7.5)
    a2.add_patch(Rectangle((0.9, 1.05), 2.7, 0.35, fc=LBLUE, ec=NAVY, lw=0.8))
    a2.text(2.25, 1.55, "perception latency $L$", ha="center", fontsize=8)
    a2.add_patch(Rectangle((3.6, 1.05), 2.7, 0.35, fc="#dff0e5", ec="#2e7d4f", lw=0.8))
    a2.text(4.95, 1.55, "slack $S = t_{cmd} - t_{ready}$", ha="center", fontsize=8, color="#2e7d4f")
    a2.add_patch(Rectangle((6.3, 1.05), 0.6, 0.35, fc=LORANGE, ec=ORANGE, lw=0.8))
    a2.text(6.6, 1.55, r"$\tau_{on}$", ha="center", fontsize=8)
    a2.add_patch(Rectangle((6.9, 1.05), 1.6, 0.35, fc=ORANGE, ec=ORANGE, lw=0.8, alpha=0.75))
    a2.text(7.7, 1.55, "valve open", ha="center", fontsize=8)
    a2.annotate("", xy=(7.2, 2.25), xytext=(0.3, 2.25), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=0.9))
    a2.text(3.75, 2.38, "transit window $D/v$", ha="center", fontsize=8, color=GRAY)
    fig.tight_layout(h_pad=0.2)
    fig.savefig(f"{OUT}/fig_timing.pdf")
    fig.savefig(f"{OUT}/fig_timing.png", dpi=200)
    plt.close(fig)


def framework():
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    rows = [
        (7.2, "(a) Perception", NAVY, LBLUE,
         ["Roboflow 100\nweed-crop-aerial\n823 / 235 / 118 images", "YOLOv8n fine-tuning\n640 x 640 px, 50 epochs",
          "Test-set evaluation\nP, R, mAP, inference time"]),
        (4.75, "(b) Timing model", "#2e7d4f", "#dff0e5",
         ["End-to-end latency $L$\nmedian, spread, $L_{0.99}$", "Slack and feasibility\n$S_i \\geq 0$",
          "Spray window $W$ and\nspeed limit $v_{max}(L_q)$"]),
        (2.3, "(c) Simulation", ORANGE, LORANGE,
         ["Monte Carlo fields\nPoisson weeds, 20 seeds,\ndetector R and P from (a)",
          "Three actuation policies\nsame fields and latencies", "Metrics\ntiming hit, coverage,\nvalve-open time, cycles"]),
    ]
    xs = [0.75, 5.25, 9.75]
    w, h = 3.5, 1.45
    for y, lab, ec, fc, items in rows:
        ax.add_patch(Rectangle((0.5, y - 0.2), 13.0, h + 0.75, fc="none", ec=GRAY, ls="--", lw=0.7))
        ax.text(0.65, y + h + 0.3, lab, ha="left", va="center", fontsize=8.5, color=ec, style="italic")
        for i, (x, t) in enumerate(zip(xs, items)):
            box(ax, x, y, w, h, t, fc=fc, ec=ec, fs=8)
            if i < 2:
                arrow(ax, (x + w, y + h / 2), (xs[i + 1], y + h / 2))
    arrow(ax, (xs[1] + w / 2, 4.75), (xs[1] + w / 2, 2.3 + h), c=GRAY)
    arrow(ax, (xs[1] + w / 2, 2.3 - 0.2), (xs[1] + w / 2, 1.55), c=GRAY)
    box(ax, 0.5, 0.1, 13.0, 1.45, "(d) Analyses: vehicle speed, weed density, operating envelope, latency profiles, "
        "nozzle spacing,\nlocalisation error and margin, odometry bias, valve response, latency spikes, detector quality,"
        "\nmerge rule and paired statistical tests, leading to design guidelines", fc=LGRAY, ec=GRAY, fs=8)
    fig.savefig(f"{OUT}/fig_framework.pdf")
    fig.savefig(f"{OUT}/fig_framework.png", dpi=200)
    plt.close(fig)


INK = "#22262e"
pipeline()
timing()
framework()
