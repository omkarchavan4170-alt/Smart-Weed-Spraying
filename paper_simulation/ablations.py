import json
import os
import sys
from dataclasses import replace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from swcsim import Config, build_scenario, POLICIES
from swcsim.model import merge
from swcsim.policies import window_intervals, _evaluate

from experiments import run, plot_lines, COLORS, MARK, SEEDS

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
os.makedirs(OUT, exist_ok=True)
PROP = "Per-lane spray windows (proposed)"
FIX = "Per-lane EDF, fixed durations"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)


def abl_margin(base):
    margins = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
    sigmas = [0.0, 0.01, 0.02, 0.04]
    rows = []
    for sg in sigmas:
        for m in margins:
            r = run(replace(base, margin=m, pos_sigma=sg), [PROP])[PROP]
            rows.append({"pos_sigma": sg, "margin": m, "timing": r["timing_hit_rate"],
                         "herbicide": r["herbicide_pct"]})
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.4))
    shades = ["#0b2545", "#1f4e79", "#5b8db8", "#a9c6e0"]
    for sg, c in zip(sigmas, shades):
        sub = [r for r in rows if r["pos_sigma"] == sg]
        x = np.array(margins) * 100
        lab = f"$\\sigma_y$ = {sg * 100:.0f} cm"
        axs[0].plot(x, [100 * r["timing"][0] for r in sub], marker="o", ms=3, lw=1.3, color=c, label=lab)
        axs[1].plot(x, [r["herbicide"][0] for r in sub], marker="o", ms=3, lw=1.3, color=c, label=lab)
    axs[0].set_ylabel("Timing hit rate of detected weeds (%)")
    axs[1].set_ylabel("Valve-open time (% of broadcast)")
    for a in axs:
        a.set_xlabel("Safety margin $\\delta$ (cm)")
        a.grid(alpha=0.25, lw=0.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig_margin")
    return rows


def abl_speed_error(base):
    rows = []
    for d in [1.0, 1.5, 2.5]:
        for e in [0.0, 0.01, 0.02, 0.04]:
            for m in [0.03, 0.06]:
                r = run(replace(base, cam_to_nozzle=d, speed_bias=e, margin=m, pos_sigma=0.01), [PROP])[PROP]
                rows.append({"cam_to_nozzle": d, "speed_bias": e, "margin": m,
                             "timing": r["timing_hit_rate"], "herbicide": r["herbicide_pct"]})
    return rows


def abl_merge(base):
    rows = []
    for dens in [0.5, 1, 2, 4, 8]:
        cfg = replace(base, weed_density=dens)
        gap = cfg.valve_on + cfg.valve_off
        acc = {True: [], False: []}
        for s in SEEDS:
            scen = build_scenario(replace(cfg, seed=s))
            for mg in (True, False):
                lanes, late = window_intervals(scen, merge_gap=mg)
                ev = _evaluate(scen, lanes, late)
                short = 0
                for iv in lanes.values():
                    iv = merge(iv)
                    short += sum(1 for a, b in zip(iv, iv[1:]) if b[0] - a[1] < gap)
                ev["short_gaps_per_m"] = short / cfg.field_length
                acc[mg].append(ev)
        row = {"density": dens}
        for mg, name in ((True, "merge"), (False, "no_merge")):
            row[name] = {k: float(np.mean([e[k] for e in acc[mg]]))
                         for k in ("timing_hit_rate", "herbicide_pct", "switches_per_m", "short_gaps_per_m")}
        rows.append(row)
    return rows


def abl_valve(base):
    taus = [0.010, 0.030, 0.050, 0.080, 0.120]
    pol = [FIX, PROP]
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for a, v in zip(axs, [2.0, 3.0]):
        data = [run(replace(base, speed=v, valve_on=t, valve_off=2 * t / 3), pol) for t in taus]
        plot_lines(a, np.array(taus) * 1000, data, "timing_hit_rate", pol, 100)
        a.set_title(f"Vehicle speed {v:.1f} m/s", fontsize=9)
        a.set_xlabel("Valve opening time $\\tau_{on}$ (ms)")
        a.set_ylabel("Timing hit rate of detected weeds (%)")
        a.grid(alpha=0.25, lw=0.5)
        out[f"{v:.1f}"] = {f"{t * 1000:.0f}": d for t, d in zip(taus, data)}
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig_valve")
    return out


def abl_detector(base):
    recalls = [0.60, 0.70, 0.777, 0.85, 0.95]
    precs = [0.50, 0.60, 0.695, 0.80, 0.90]
    cov = np.zeros((len(precs), len(recalls)))
    herb = np.zeros_like(cov)
    for i, p in enumerate(precs):
        for j, r in enumerate(recalls):
            res = run(replace(base, recall=r, precision=p), [PROP], seeds=range(10))[PROP]
            cov[i, j] = 100 * res["hit_rate"][0]
            herb[i, j] = res["herbicide_pct"][0]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for a, g, lab, cmap in ((axs[0], cov, "Weeds sprayed (%)", "Blues"),
                            (axs[1], herb, "Valve-open time (%)", "Oranges")):
        im = a.imshow(g, origin="lower", cmap=cmap, aspect="auto")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                a.text(j, i, f"{g[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                       color="white" if (g[i, j] - g.min()) > 0.55 * (g.max() - g.min()) else "black")
        a.set_xticks(range(len(recalls)))
        a.set_xticklabels([f"{r:g}" for r in recalls])
        a.set_yticks(range(len(precs)))
        a.set_yticklabels([f"{p:g}" for p in precs])
        a.set_xlabel("Detector recall")
        a.set_ylabel("Detector precision")
        a.set_title(lab, fontsize=9)
    save(fig, "fig_detector")
    return {"recall": recalls, "precision": precs, "coverage": cov.tolist(), "herbicide": herb.tolist()}


def abl_spikes(base):
    rows = []
    v99 = (base.cam_to_nozzle - base.margin) / (0.362 + 1 / base.fps + base.control_latency + base.valve_on)
    for p in [0.0, 0.01, 0.02, 0.05, 0.10]:
        cfg = replace(base, spike_prob=p)
        rng = np.random.default_rng(7)
        from swcsim.model import sample_latency
        lat = sample_latency(rng, cfg, 200000)
        row = {"spike_prob": p, "p99_ms": float(1000 * np.quantile(lat, 0.99))}
        v_new = (base.cam_to_nozzle - base.margin) / (row["p99_ms"] / 1000 + 1 / base.fps
                                                      + base.control_latency + base.valve_on)
        row["redesign_speed"] = float(v_new)
        for key, v in (("2.0", 2.0), ("v99_nominal", v99), ("v_redesign", v_new)):
            r = run(replace(cfg, speed=v), [FIX, PROP])
            row[key] = {k: r[k]["timing_hit_rate"] for k in r}
        rows.append(row)
    return rows


def stats(base):
    out = {}
    for name, cfg in (("2 m/s, 2 plants/m2", base), ("2 m/s, 8 plants/m2", replace(base, weed_density=8)),
                      ("3 m/s, 2 plants/m2", replace(base, speed=3.0))):
        a, b = [], []
        for s in SEEDS:
            scen = build_scenario(replace(cfg, seed=s))
            a.append(POLICIES[PROP](scen))
            b.append(POLICIES[FIX](scen))
        out[name] = {}
        for k in ("timing_hit_rate", "hit_rate", "herbicide_pct", "switches_per_m"):
            x = np.array([r[k] for r in a])
            y = np.array([r[k] for r in b])
            d = x - y
            res = wilcoxon(x, y, zero_method="zsplit")
            out[name][k] = {"proposed": float(x.mean()), "fixed": float(y.mean()),
                            "diff": float(d.mean()), "diff_ci": float(1.96 * d.std(ddof=1) / np.sqrt(len(d))),
                            "p": float(res.pvalue), "wins": int((d > 0).sum())}
    return out


if __name__ == "__main__":
    base = Config()
    res = {}
    for name, fn in (("margin", abl_margin), ("speed_error", abl_speed_error), ("merge", abl_merge),
                     ("valve", abl_valve), ("detector", abl_detector), ("spikes", abl_spikes),
                     ("stats", stats)):
        res[name] = fn(base)
        print(name, "done", flush=True)
    with open(f"{OUT}/ablations.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
