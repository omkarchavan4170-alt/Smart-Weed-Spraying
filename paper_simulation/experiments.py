import json
import os
import sys
from dataclasses import replace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from swcsim import Config, build_scenario, POLICIES

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
SEEDS = range(20)
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
})
COLORS = {"Serialized EDF (single queue)": "#9a9a9a",
          "Per-lane EDF, fixed durations": "#d08a2e",
          "Per-lane spray windows (proposed)": "#1f4e79"}
MARK = {"Serialized EDF (single queue)": "s",
        "Per-lane EDF, fixed durations": "^",
        "Per-lane spray windows (proposed)": "o"}


def run(cfg, policies=None, seeds=SEEDS):
    policies = policies or list(POLICIES)
    res = {p: [] for p in policies}
    for s in seeds:
        scen = build_scenario(replace(cfg, seed=s))
        for p in policies:
            res[p].append(POLICIES[p](scen))
    out = {}
    for p, rows in res.items():
        out[p] = {}
        for k in rows[0]:
            vals = np.array([r[k] for r in rows], dtype=float)
            out[p][k] = (float(vals.mean()), float(1.96 * vals.std(ddof=1) / np.sqrt(len(vals))))
    return out


def plot_lines(ax, xs, data, key, policies, scale=1.0):
    for p in policies:
        m = np.array([d[p][key][0] for d in data]) * scale
        c = np.array([d[p][key][1] for d in data]) * scale
        ax.plot(xs, m, marker=MARK[p], ms=3.5, lw=1.3, color=COLORS[p], label=p)
        ax.fill_between(xs, m - c, m + c, color=COLORS[p], alpha=0.15, lw=0)


def max_speed(cfg, latency):
    period = 1.0 / cfg.fps
    return (cfg.cam_to_nozzle - cfg.margin) / (latency + period + cfg.control_latency + cfg.valve_on)


def exp_speed(base):
    speeds = np.arange(0.5, 4.51, 0.5)
    data = [run(replace(base, speed=v)) for v in speeds]
    pol = list(POLICIES)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    plot_lines(axs[0], speeds, data, "timing_hit_rate", pol, 100)
    axs[0].set_ylabel("Timing hit rate of detected weeds (%)")
    plot_lines(axs[1], speeds, data, "hit_rate", pol, 100)
    axs[1].set_ylabel("Weeds sprayed, all weeds (%)")
    plot_lines(axs[2], speeds, data, "herbicide_pct", pol)
    axs[2].set_ylabel("Valve-open time (% of broadcast)")
    for a in axs:
        a.set_xlabel("Vehicle speed (m/s)")
        a.grid(alpha=0.25, lw=0.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_speed.pdf")
    fig.savefig(f"{OUT}/fig_speed.png", dpi=200)
    plt.close(fig)
    return {f"{v:.1f}": d for v, d in zip(speeds, data)}


def exp_density(base):
    dens = [0.5, 1, 2, 4, 8]
    pol = ["Per-lane EDF, fixed durations", "Per-lane spray windows (proposed)"]
    data = [run(replace(base, weed_density=d), pol) for d in dens]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    plot_lines(axs[0], dens, data, "timing_hit_rate", pol, 100)
    axs[0].set_ylabel("Timing hit rate of detected weeds (%)")
    plot_lines(axs[1], dens, data, "herbicide_pct", pol)
    axs[1].set_ylabel("Valve-open time (% of broadcast)")
    plot_lines(axs[2], dens, data, "switches_per_m", pol)
    axs[2].set_ylabel("Valve cycles per metre travelled")
    for a in axs:
        a.set_xscale("log", base=2)
        a.set_xticks(dens)
        a.set_xticklabels([str(d) for d in dens])
        a.set_xlabel("Weed density (plants/m$^2$)")
        a.grid(alpha=0.25, lw=0.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_density.pdf")
    fig.savefig(f"{OUT}/fig_density.png", dpi=200)
    plt.close(fig)
    return {str(d): x for d, x in zip(dens, data)}


def exp_envelope(base):
    speeds = np.arange(0.5, 5.01, 0.25)
    dists = np.arange(0.5, 2.51, 0.25)
    pol = ["Per-lane spray windows (proposed)"]
    grid = np.zeros((len(dists), len(speeds)))
    for i, d in enumerate(dists):
        for j, v in enumerate(speeds):
            r = run(replace(base, speed=v, cam_to_nozzle=d), pol, seeds=range(8))
            grid[i, j] = 100 * r[pol[0]]["timing_hit_rate"][0]
    mean_lat = base.latency_median * np.exp(base.latency_sigma ** 2 / 2)
    q99 = base.latency_median * np.exp(norm.ppf(0.99) * base.latency_sigma)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    im = ax.pcolormesh(speeds, dists, grid, cmap="Blues", vmin=0, vmax=100, shading="nearest")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Timing hit rate (%)")
    dd = np.linspace(0.5, 2.5, 50)
    ax.plot([max_speed(replace(base, cam_to_nozzle=x), mean_lat) for x in dd], dd,
            color="#d08a2e", lw=1.4, ls="--", label="$v_{max}$ from mean latency")
    ax.plot([max_speed(replace(base, cam_to_nozzle=x), q99) for x in dd], dd,
            color="#a93226", lw=1.4, label="$v_{max}$ from 99th percentile")
    ax.set_xlim(speeds[0], speeds[-1])
    ax.set_ylim(dists[0], dists[-1])
    ax.set_xlabel("Vehicle speed (m/s)")
    ax.set_ylabel("Camera-to-nozzle distance (m)")
    ax.legend(loc="upper left", frameon=True, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_envelope.pdf")
    fig.savefig(f"{OUT}/fig_envelope.png", dpi=200)
    plt.close(fig)

    rows = []
    for name, lat in [("mean", mean_lat), ("p95", base.latency_median * np.exp(norm.ppf(0.95) * base.latency_sigma)),
                      ("p99", q99)]:
        v = max_speed(base, lat)
        r = run(replace(base, speed=v), pol)
        rows.append({"design": name, "latency_s": lat, "speed": v,
                     "timing_hit": r[pol[0]]["timing_hit_rate"], "deadline_miss": r[pol[0]]["deadline_miss"]})
    return {"grid": grid.tolist(), "speeds": speeds.tolist(), "dists": dists.tolist(), "design": rows}


def exp_latency_profiles(base):
    pol = ["Per-lane spray windows (proposed)"]
    rows = []
    for med in [0.06, 0.12, 0.18, 0.25]:
        for sig in [0.15, 0.30, 0.45]:
            safe = 0.0
            for v in np.arange(0.5, 8.01, 0.25):
                r = run(replace(base, speed=v, latency_median=med, latency_sigma=sig), pol, seeds=range(8))
                if r[pol[0]]["timing_hit_rate"][0] >= 0.99:
                    safe = v
                else:
                    break
            q99 = med * np.exp(norm.ppf(0.99) * sig)
            rows.append({"median_ms": med * 1000, "sigma": sig, "safe_speed": safe,
                         "vmax_p99": max_speed(base, q99)})
    return rows


def exp_lanes(base):
    rows = []
    width = base.lane_width * base.n_lanes
    for w in [0.125, 0.25, 0.5, 1.0]:
        cfg = replace(base, lane_width=w, n_lanes=int(round(width / w)))
        r = run(cfg)
        rows.append({"lane_width": w, "n_lanes": cfg.n_lanes,
                     **{p: {"hit": r[p]["hit_rate"], "timing": r[p]["timing_hit_rate"],
                            "herbicide": r[p]["herbicide_pct"]} for p in r}})
    return rows


if __name__ == "__main__":
    base = Config()
    results = {"config": base.__dict__}
    results["speed"] = exp_speed(base)
    print("speed done", flush=True)
    results["density"] = exp_density(base)
    print("density done", flush=True)
    results["envelope"] = exp_envelope(base)
    print("envelope done", flush=True)
    results["latency_profiles"] = exp_latency_profiles(base)
    print("profiles done", flush=True)
    results["lanes"] = exp_lanes(base)
    print("lanes done", flush=True)
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
