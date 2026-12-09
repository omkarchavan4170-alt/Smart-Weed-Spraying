# Timing-aware spot spraying simulator

Monte Carlo simulator used in the paper "Timing-aware spot spraying with deep-learning weed detection: per-nozzle spray windows and a latency-quantile speed limit". It compares three actuation policies under perception latency:

- single-queue non-preemptive EDF, where every target is charged the full frame latency
- per-lane non-preemptive EDF with fixed, confidence-based spray durations
- per-lane spray windows derived from target size and vehicle speed, with window merging (proposed)

No hardware is needed. Latency, valve and footprint values are assumptions that can be replaced by measured values.

## Requirements

Python 3.9 or later.

```
pip install -r requirements.txt
```

## Reproduce the results of the paper

Run from this folder. Figures, `results.json` and `ablations.json` are written to `results/`:

```
python experiments.py results
python ablations.py results
python diagrams.py results
python detector_figure.py ../outputs/weed_train-2 results
```

| Script | Content |
|---|---|
| `experiments.py` | E1 to E5: vehicle speed, weed density, operating envelope and speed design, latency profiles, nozzle spacing |
| `ablations.py` | E6 to E11: localisation error and margin, odometry bias, valve response, latency spikes, detector quality, merge rule, and the paired Wilcoxon tests |
| `diagrams.py` | framework, pipeline and timing diagrams |
| `detector_figure.py` | detector training figure, drawn from the Ultralytics run folder `../outputs/weed_train-2` |

The two experiment scripts take about 30 s together on one CPU core. All random fields use fixed seeds, so a new run gives the same `results.json` and `ablations.json` as the files in `results/`.

## Use the simulator directly

```python
from swcsim import Config, build_scenario, POLICIES

scenario = build_scenario(Config(speed=2.0, cam_to_nozzle=1.5, seed=0))
for name, policy in POLICIES.items():
    print(name, policy(scenario))
```

## Parameters

All parameters are in `swcsim/model.py` (`Config`). The default detector recall (0.777) and precision (0.695) are the weed-class test results of the trained YOLOv8n model. Replace `latency_median` and `latency_sigma` with values fitted to the measured end-to-end latency of your pipeline.

Error and disturbance parameters (all off by default):

| Parameter | Meaning |
|---|---|
| `pos_sigma` | standard deviation of the along-track position error of each weed (m) |
| `speed_bias` | relative error of the speed estimate used to predict arrival time |
| `spike_prob` | share of frames whose latency is multiplied by a factor drawn from `spike_factor` |

Policies plan with the predicted arrival time `t_plan`. Metrics are computed with the true arrival time `t_arrive`.

## Output metrics

| Metric | Name in the paper | Meaning |
|---|---|---|
| `timing_hit_rate` | THR | share of detected weeds fully covered by an open valve interval |
| `hit_rate` | WC | share of all weeds fully covered |
| `deadline_miss` | deadline-miss ratio | share of spraying jobs that a policy marked as late or dropped |
| `herbicide_pct` | VOR | total valve-open time as a percentage of broadcast spraying |
| `switches_per_m` | cycles per metre | valve opening cycles per metre of travel |
