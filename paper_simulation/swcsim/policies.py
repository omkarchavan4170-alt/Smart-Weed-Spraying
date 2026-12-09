import heapq
from collections import defaultdict

from .model import conf_duration, covered, merge


def _evaluate(scen, lane_intervals, dropped):
    cfg = scen.cfg
    merged = {k: merge(v) for k, v in lane_intervals.items()}
    real = [t for t in scen.targets if t.real]
    det_real = [t for t in real if t.detected]
    hits = [t for t in real if covered((t.t_arrive, t.t_arrive + t.dwell), merged.get(t.lane, []))]
    det_hits = [t for t in hits if t.detected]
    open_time = sum(e - s for iv in merged.values() for s, e in iv)
    broadcast = cfg.n_lanes * cfg.field_length / cfg.speed
    switches = sum(len(iv) for iv in merged.values())
    n_jobs = sum(1 for t in scen.targets if t.detected)
    return {
        "weeds": len(real),
        "hit_rate": len(hits) / max(1, len(real)),
        "timing_hit_rate": len(det_hits) / max(1, len(det_real)),
        "deadline_miss": dropped / max(1, n_jobs),
        "herbicide_pct": 100.0 * open_time / broadcast,
        "switches_per_m": switches / cfg.field_length,
    }


def serialized_edf(scen):
    cfg = scen.cfg
    jobs = sorted((t for t in scen.targets if t.detected), key=lambda t: t.t_ready)
    heap, i, now, late = [], 0, 0.0, 0
    lanes = defaultdict(list)
    while i < len(jobs) or heap:
        while i < len(jobs) and jobs[i].t_ready <= now:
            t = jobs[i]
            heapq.heappush(heap, (t.t_plan - cfg.valve_on, i, t))
            i += 1
        if not heap:
            now = jobs[i].t_ready
            continue
        deadline, _, t = heapq.heappop(heap)
        k = int(round(t.t_capture * cfg.fps))
        now += scen.frame_latency[k]
        if now <= deadline:
            lanes[t.lane].append((t.t_plan, t.t_plan + conf_duration(t.conf)))
        else:
            late += 1
    return _evaluate(scen, lanes, late)


def lane_edf_fixed(scen):
    cfg = scen.cfg
    per_lane = defaultdict(list)
    for t in scen.targets:
        if t.detected:
            per_lane[t.lane].append(t)
    lanes, dropped = defaultdict(list), 0
    for lane, jobs in per_lane.items():
        jobs.sort(key=lambda t: t.t_ready)
        heap, i, free = [], 0, 0.0
        while i < len(jobs) or heap:
            if not heap:
                free = max(free, jobs[i].t_ready)
            while i < len(jobs) and jobs[i].t_ready <= free:
                t = jobs[i]
                heapq.heappush(heap, (t.t_plan - cfg.valve_on, i, t))
                i += 1
            if not heap:
                continue
            deadline, _, t = heapq.heappop(heap)
            window = (t.t_plan, t.t_plan + t.dwell)
            if covered(window, merge(lanes[lane])):
                continue
            cmd = max(free, t.t_ready, deadline)
            if cmd > t.t_plan + t.dwell - cfg.valve_on:
                dropped += 1
                continue
            dur = conf_duration(t.conf)
            lanes[lane].append((cmd + cfg.valve_on, cmd + cfg.valve_on + dur))
            free = cmd + cfg.valve_on + dur + cfg.valve_off
    return _evaluate(scen, lanes, dropped)


def window_intervals(scen, merge_gap=True):
    cfg = scen.cfg
    m = cfg.margin / cfg.speed
    lanes, late = defaultdict(list), 0
    for t in scen.targets:
        if not t.detected:
            continue
        start, end = t.t_plan - m, t.t_plan + t.dwell + m
        if t.t_ready > start - cfg.valve_on:
            late += 1
            if t.t_ready + cfg.valve_on < end:
                lanes[t.lane].append((t.t_ready + cfg.valve_on, end))
            continue
        lanes[t.lane].append((start, end))
    if merge_gap:
        gap = cfg.valve_on + cfg.valve_off
        for k, iv in lanes.items():
            iv = merge(iv)
            out = [list(iv[0])]
            for s, e in iv[1:]:
                if s - out[-1][1] < gap:
                    out[-1][1] = max(out[-1][1], e)
                else:
                    out.append([s, e])
            lanes[k] = [tuple(x) for x in out]
    return lanes, late


def lane_windows(scen, merge_gap=True):
    lanes, late = window_intervals(scen, merge_gap)
    return _evaluate(scen, lanes, late)


POLICIES = {
    "Serialized EDF (single queue)": serialized_edf,
    "Per-lane EDF, fixed durations": lane_edf_fixed,
    "Per-lane spray windows (proposed)": lane_windows,
}
