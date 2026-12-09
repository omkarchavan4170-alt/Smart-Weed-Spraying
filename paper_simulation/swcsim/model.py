from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    speed: float = 2.0
    cam_to_nozzle: float = 1.5
    field_length: float = 60.0
    lane_width: float = 0.25
    n_lanes: int = 12
    weed_density: float = 2.0
    weed_size: tuple = (0.03, 0.10)
    fps: float = 15.0
    latency_median: float = 0.180
    latency_sigma: float = 0.30
    control_latency: float = 0.005
    valve_on: float = 0.030
    valve_off: float = 0.020
    footprint: float = 0.05
    margin: float = 0.02
    recall: float = 0.777
    precision: float = 0.695
    conf_true: tuple = (6.0, 2.0)
    conf_false: tuple = (2.5, 2.5)
    pos_sigma: float = 0.0
    speed_bias: float = 0.0
    spike_prob: float = 0.0
    spike_factor: tuple = (2.0, 4.0)
    seed: int = 0


@dataclass
class Target:
    x: float
    y: float
    size: float
    real: bool
    detected: bool
    conf: float
    lane: int
    t_cam: float = 0.0
    t_capture: float = 0.0
    t_ready: float = 0.0
    t_arrive: float = 0.0
    t_plan: float = 0.0
    dwell: float = 0.0


@dataclass
class Scenario:
    cfg: Config
    targets: list = field(default_factory=list)
    frame_latency: dict = field(default_factory=dict)


def sample_latency(rng, cfg, n):
    lat = rng.lognormal(np.log(cfg.latency_median), cfg.latency_sigma, n)
    if cfg.spike_prob > 0:
        spike = rng.random(n) < cfg.spike_prob
        lat[spike] *= rng.uniform(*cfg.spike_factor, int(spike.sum()))
    return lat


def build_scenario(cfg):
    rng = np.random.default_rng(cfg.seed)
    width = cfg.lane_width * cfg.n_lanes
    n_weeds = rng.poisson(cfg.weed_density * width * cfg.field_length)
    xs = rng.uniform(0, width, n_weeds)
    ys = rng.uniform(0, cfg.field_length, n_weeds)
    sizes = rng.uniform(*cfg.weed_size, n_weeds)
    detected = rng.random(n_weeds) < cfg.recall
    n_tp = int(detected.sum())
    n_fp = rng.poisson(n_tp * (1 - cfg.precision) / cfg.precision)
    fx = rng.uniform(0, width, n_fp)
    fy = rng.uniform(0, cfg.field_length, n_fp)
    fs = rng.uniform(*cfg.weed_size, n_fp)

    targets = []
    for x, y, s, d in zip(xs, ys, sizes, detected):
        targets.append(Target(x, y, s, True, bool(d), float(rng.beta(*cfg.conf_true)),
                              min(int(x // cfg.lane_width), cfg.n_lanes - 1)))
    for x, y, s in zip(fx, fy, fs):
        targets.append(Target(x, y, s, False, True, float(rng.beta(*cfg.conf_false)),
                              min(int(x // cfg.lane_width), cfg.n_lanes - 1)))

    period = 1.0 / cfg.fps
    n_frames = int(np.ceil(cfg.field_length / cfg.speed / period)) + 2
    lat = sample_latency(rng, cfg, n_frames)
    est = np.random.default_rng(cfg.seed + 100000)
    v_est = cfg.speed * (1.0 + cfg.speed_bias)
    scen = Scenario(cfg)
    for t in targets:
        t.t_cam = t.y / cfg.speed
        k = int(np.ceil(t.t_cam / period))
        t.t_capture = k * period
        t.t_ready = t.t_capture + lat[k] + cfg.control_latency
        t.t_arrive = t.t_cam + cfg.cam_to_nozzle / cfg.speed
        dy = est.normal(0.0, cfg.pos_sigma) if cfg.pos_sigma > 0 else 0.0
        t.t_plan = t.t_cam + (cfg.cam_to_nozzle + dy) / v_est
        t.dwell = (t.size + cfg.footprint) / cfg.speed
        scen.frame_latency[k] = lat[k]
    scen.targets = targets
    return scen


def merge(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for a, b in intervals[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(i) for i in out]


def covered(window, intervals):
    a, b = window
    for s, e in intervals:
        if s <= a + 1e-9 and e >= b - 1e-9:
            return True
    return False


def conf_duration(c):
    if c >= 0.85:
        return 0.70
    if c >= 0.70:
        return 0.40
    return 0.20
