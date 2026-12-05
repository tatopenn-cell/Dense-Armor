"""Intel Research Lab laser log: false alarms by scene and by motion, delay on injected faults.

The log is a real recording of a robot with a front laser of 180 beams moving in a building,
13631 scans in 45 minutes. It is not copied here; download it from
http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/intel.clf
(sha256 8db0ad6231b48bad4118e6a2dc78e83213b2c306be3b4ed80a90969891abfe7b).

Readings out of range are in the log (81.83 m, 2.8% of the readings); as in
``lidar_sim.py`` every reading is clipped to 10 m. The log has no faults: the four faults of
``lidar_sim.py`` are injected in the real scans, so the delays are those of simulated faults.
The detectors and their settings are those of ``lidar_sim.py``, except that ADWIN reads the
change of the mean range against the mean of the previous 10 s, since this robot has no cycle.

The labels of scene and motion are our own rules on the last 10 s, fixed before reading any
alarm; the log does not say where the rooms are. Alarms are counted after 10 minutes.

Command, from the repository root:

    python benchmarks/lidar_intel.py intel.clf --out benchmarks/lidar_intel.json

    python benchmarks/lidar_intel.py intel.clf --smoke
"""

import argparse
import json
import time

import numpy as np

from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis
from dense_armor.core.online.drift.adwin import ADWIN
from dense_armor.core.signals.vision.reduce import RandomProjection

BEAMS = 180
MAX_R = 10.0
K = 8
THRESHOLD = 7.0
CONSECUTIVE = 5
WARMUP_S = 600.0
PAST_S = 10.0
SCENE_S = 10.0
FAULTS = ("obstacle", "drift", "dirt", "dropout")
SCENES = ("stable_corridor", "scene_change", "other")


def load(path):
    ranges, theta, xy, t = [], [], [], []
    with open(path, errors="replace") as f:
        for line in f:
            p = line.split()
            if p and p[0] == "FLASER":
                n = int(p[1])
                rest = p[2 + n :]
                ranges.append(np.array(p[2 : 2 + n], float))
                xy.append((float(rest[0]), float(rest[1])))
                theta.append(float(rest[2]))
                t.append(float(rest[-1]))
    t = np.maximum.accumulate(np.array(t))
    return np.vstack(ranges), np.unwrap(theta), np.array(xy), t - t[0]


def scenes(ranges, theta, xy, t):
    """Label every scan from its last SCENE_S seconds; the detectors are not used."""
    clipped = np.minimum(ranges, MAX_R)
    width = np.median(clipped[:, :15], axis=1) + np.median(clipped[:, -15:], axis=1)
    step = np.r_[0.0, np.sqrt((np.diff(xy, axis=0) ** 2).sum(axis=1))]
    out = []
    for i in range(len(t)):
        j = int(np.searchsorted(t, t[i] - SCENE_S))
        w = width[j : i + 1]
        spread = np.percentile(w, 95) - np.percentile(w, 5)
        turn = np.degrees(np.ptp(theta[j : i + 1]))
        moved = step[j + 1 : i + 1].sum()
        if w.max() < 3.0 and spread < 0.6 and turn < 20.0 and moved > 1.0:
            out.append("stable_corridor")
        elif spread > 1.0 or turn > 45.0:
            out.append("scene_change")
        else:
            out.append("other")
    return np.array(out)


MOTIONS = ("rotation", "straight", "still_or_slow")


def motions(theta, xy, t):
    """Rotation, straight or still, from the odometry of the last SCENE_S seconds."""
    step = np.r_[0.0, np.sqrt((np.diff(xy, axis=0) ** 2).sum(axis=1))]
    out = []
    for i in range(len(t)):
        j = int(np.searchsorted(t, t[i] - SCENE_S))
        if np.degrees(np.ptp(theta[j : i + 1])) >= 20.0:
            out.append("rotation")
        elif step[j + 1 : i + 1].sum() > 1.0:
            out.append("straight")
        else:
            out.append("still_or_slow")
    return np.array(out)


def inject(r, fault, since, rng):
    r = r.copy()
    if fault == "obstacle":
        r[60:72] = np.minimum(r[60:72], 2.0)
    elif fault == "drift":
        r = r + 0.01 * since / 60.0
    elif fault == "dirt":
        r[20:40] = 0.3
    elif fault == "dropout" and int(since / 10.0) % 2 == 0:
        r[rng.random(BEAMS) < 0.3] = MAX_R
    return r


def run(ranges, t, seed, fault=None, onset_s=None):
    rng = np.random.default_rng(seed)
    projection = RandomProjection(k=K, seed=seed, input_dim=BEAMS)
    maha = OnlineRobustMahalanobis(
        feature_keys=[f"p{j}" for j in range(K)], threshold=THRESHOLD, seed=seed
    )
    adwin = ADWIN()
    means = []
    streak = 0
    alarms = {"mahalanobis": [], "adwin": []}
    for i, raw in enumerate(ranges):
        r = raw
        if fault and t[i] >= onset_s:
            r = inject(r, fault, t[i] - onset_s, rng)
        r = np.clip(r, 0.05, MAX_R)
        p = projection.transform_one({f"r{k}": float(v) for k, v in enumerate(r)})
        score = maha.score_one(p)
        maha.learn_one(p)
        streak = streak + 1 if score > THRESHOLD else 0
        if streak == CONSECUTIVE:
            alarms["mahalanobis"].append(i)
        m = float(np.mean(r))
        j = int(np.searchsorted(t, t[i] - PAST_S))
        if t[i] >= PAST_S and j < len(means):
            adwin.update(abs(m - float(np.mean(means[j:]))))
            if adwin.drift_detected:
                alarms["adwin"].append(i)
        means.append(m)
    return alarms


def first_after(steps, t, onset_s):
    later = [t[i] - onset_s for i in steps if t[i] >= onset_s]
    return round(float(later[0]), 1) if later else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="lidar_intel.json")
    a = ap.parse_args()
    ranges, theta, xy, t = load(a.log)
    if a.smoke:
        keep = t <= 840.0
        ranges, theta, xy, t = ranges[keep], theta[keep], xy[keep], t[keep]
    onsets = [720.0] if a.smoke else [1200.0, 1380.0, 1560.0, 1740.0, 1920.0]
    label = scenes(ranges, theta, xy, t)
    dt = np.r_[0.0, np.diff(t)]
    quiet = t >= WARMUP_S
    res = {
        "scans": len(t),
        "duration_s": float(t[-1]),
        "share_max_range_81": float((ranges > 81.0).mean()),
        "share_above_10m": float((ranges > MAX_R).mean()),
        "smoke": a.smoke,
        "faultless": {},
        "faults": {},
    }
    t0 = time.perf_counter()
    clean = {}
    for seed in range(len(onsets)):
        clean[seed] = run(ranges, t, seed)
    res["microseconds_per_scan"] = (
        (time.perf_counter() - t0) / len(onsets) / len(t) * 1e6
    )
    for scene in SCENES:
        hours = float(dt[quiet & (label == scene)].sum()) / 3600.0
        entry = {"hours": hours}
        for name in ("mahalanobis", "adwin"):
            entry[name] = [
                sum(1 for i in clean[s][name] if quiet[i] and label[i] == scene)
                for s in clean
            ]
        res["faultless"][scene] = entry
    motion = motions(theta, xy, t)
    res["faultless_by_motion"] = {}
    for kind in MOTIONS:
        entry = {"hours": float(dt[quiet & (motion == kind)].sum()) / 3600.0}
        for name in ("mahalanobis", "adwin"):
            entry[name] = [
                sum(1 for i in clean[s][name] if quiet[i] and motion[i] == kind)
                for s in clean
            ]
        res["faultless_by_motion"][kind] = entry
    for fault in FAULTS:
        per = {n: {"fault": [], "clean": []} for n in ("mahalanobis", "adwin")}
        for seed, onset in enumerate(onsets):
            alarms = run(ranges, t, seed, fault, onset)
            for name in per:
                per[name]["fault"].append(first_after(alarms[name], t, onset))
                per[name]["clean"].append(first_after(clean[seed][name], t, onset))
        res["faults"][fault] = per
    print(json.dumps(res, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
