"""Speed harness: every number of docs/speed.md comes from one run of this script.

Estimators on a drifting stream (20 seeds, 2000 samples, 200 discarded), the models with a
sparse path on 10 active features of 16384, and the robot-side functions. From the repository
root, with the library installed or in the tree:

    python benchmarks/speed.py

    python benchmarks/speed.py --smoke
"""

import json
import math
import os
import platform
import sys
import time
import traceback

SMOKE = os.environ.get("SPEED_SMOKE") == "1" or "--smoke" in sys.argv
N = 300 if SMOKE else 2000
SEEDS = 1 if SMOKE else 20
WARM = 50 if SMOKE else 200
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SPEED_OUT", os.path.join(HERE, "speed.json"))
ROOT = os.environ.get("SPEED_ROOT", os.path.dirname(HERE))


sys.path.append(ROOT)

import numpy as np

from dense_armor.core.online.anomaly.hst import HalfSpaceTrees as OurHST
from dense_armor.core.online.drift.adwin import ADWIN as OurADWIN
from dense_armor.core.online.forest.arf import AdaptiveRandomForestClassifier as OurARF
from dense_armor.core.online.learn.online_classifiers import OnlineGaussianNB as OurNB
from dense_armor.core.online.tree.hoeffding import HoeffdingTreeClassifier as OurHT
from dense_armor.core.signals.datasets import DriftStream

D = 4


def stream(seed):
    ds = DriftStream(n_samples=N, n_features=D, n_drifts=1, kind="sudden", seed=seed)
    return [(x.to_dict(), y) for x, y in ds.stream()]


def squash(x):
    return {k: 1.0 / (1.0 + math.exp(-v / 3.0)) for k, v in x.items()}


def models(seed):
    m = {
        "gaussian_nb": (OurNB(), "clf"),
        "hoeffding_tree": (OurHT(), "clf"),
        "adaptive_random_forest": (OurARF(n_models=10, seed=seed), "clf"),
        "half_space_trees": (
            OurHST(
                n_trees=25,
                depth=15,
                window=50,
                feature_ranges=[(0.0, 1.0)] * D,
                seed=seed,
            ),
            "anom",
        ),
    }
    return m


def run_clf(model, data):
    p_ns, l_ns = [], []
    for x, y in data:
        t0 = time.perf_counter_ns()
        model.predict_one(x)
        t1 = time.perf_counter_ns()
        model.learn_one(x, y)
        t2 = time.perf_counter_ns()
        p_ns.append(t1 - t0)
        l_ns.append(t2 - t1)
    return p_ns, l_ns


def run_anom(model, data):
    p_ns, l_ns = [], []
    for x, _ in data:
        x = squash(x)
        t0 = time.perf_counter_ns()
        model.score_one(x)
        t1 = time.perf_counter_ns()
        model.learn_one(x)
        t2 = time.perf_counter_ns()
        p_ns.append(t1 - t0)
        l_ns.append(t2 - t1)
    return p_ns, l_ns


def stats(p_ns, l_ns):
    p = np.array(p_ns[WARM:], float) / 1e3
    l = np.array(l_ns[WARM:], float) / 1e3
    t = p + l
    first = (p_ns[WARM] + l_ns[WARM]) / 1e3 if len(p_ns) > WARM else 0.0
    return {
        "predict_us_median": float(np.median(p)),
        "predict_us_p99": float(np.percentile(p, 99)),
        "predict_us_p999": float(np.percentile(p, 99.9)),
        "predict_us_max": float(p.max()),
        "learn_us_median": float(np.median(l)),
        "learn_us_p99": float(np.percentile(l, 99)),
        "learn_us_p999": float(np.percentile(l, 99.9)),
        "learn_us_max": float(l.max()),
        "total_us_median": float(np.median(t)),
        "total_us_p99": float(np.percentile(t, 99)),
        "total_us_p999": float(np.percentile(t, 99.9)),
        "total_us_max": float(t.max()),
        "first_call_us": float(first),
    }


def adwin_run(det, errs):
    ns = []
    for e in errs:
        t0 = time.perf_counter_ns()
        det.update(e)
        ns.append(time.perf_counter_ns() - t0)
    a = np.array(ns[WARM:], float) / 1e3
    first = ns[WARM] / 1e3 if len(ns) > WARM else 0.0
    return {
        "update_us_median": float(np.median(a)),
        "update_us_p99": float(np.percentile(a, 99)),
        "update_us_p999": float(np.percentile(a, 99.9)),
        "update_us_max": float(a.max()),
        "update_us_first_call": float(first),
    }


def cpu():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


res = {
    "machine": {
        "cpu": cpu(),
        "cores": os.cpu_count(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    },
    "n_samples": N,
    "seeds": SEEDS,
    "warmup_discarded": WARM,
    "versions": {},
    "runs": {},
    "errors": {},
}
try:
    import jax

    res["versions"]["jax"] = jax.__version__
except Exception:
    pass
res["versions"]["numpy"] = np.__version__


def _save():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


# resume: se il JSON esiste, riusa i run
done_seeds = set()
if os.path.exists(OUT):
    try:
        prev = json.loads(open(OUT).read())
        res["runs"] = prev.get("runs", {})
        res["errors"] = prev.get("errors", {})
        for key, rows in res["runs"].items():
            done_seeds.add(len(rows) - 1)
        print("resume: seed gia' completati", sorted(done_seeds), flush=True)
    except Exception:
        pass

_save()

for seed in range(SEEDS):
    if seed in done_seeds:
        continue
    data = stream(seed)
    for name, (model, kind) in models(seed).items():
        try:
            p, l = run_clf(model, data) if kind == "clf" else run_anom(model, data)
            res["runs"].setdefault(name, []).append(stats(p, l))
        except Exception:
            res["errors"][f"{name}|seed{seed}"] = traceback.format_exc()[-400:]
    rng = np.random.default_rng(seed)
    errs = [
        float(v)
        for v in np.concatenate(
            [rng.random(N // 2) < 0.1, rng.random(N - N // 2) < 0.5]
        )
    ]
    try:
        res["runs"].setdefault("adwin", []).append(adwin_run(OurADWIN(), errs))
    except Exception:
        res["errors"][f"adwin|seed{seed}"] = traceback.format_exc()[-400:]
    _save()
    print("seed", seed, "done", flush=True)


def timed(call, n, warm):
    ns = []
    for i in range(n + warm):
        t0 = time.perf_counter_ns()
        call(i)
        ns.append(time.perf_counter_ns() - t0)
    a = np.array(ns[warm:], float) / 1e3
    return {
        "median_us": float(np.median(a)),
        "p99_us": float(np.percentile(a, 99)),
        "p999_us": float(np.percentile(a, 99.9)),
        "max_us": float(a.max()),
    }


def sparse_models():
    """One predict plus one learn, 10 active features of 16384."""
    from dense_armor.core.online.facto import (
        FMClassifier,
        FwFMClassifier,
        HOFMClassifier,
    )
    from dense_armor.core.online.linear.glm import LinearRegression, LogisticRegression
    from dense_armor.core.online.optim import AdaGrad

    d, n, warm = 16384, 100 if SMOKE else 3000, 20 if SMOKE else 200
    keys = [f"h{i}" for i in range(d)]
    fields = {k: f"f{i % 10}" for i, k in enumerate(keys)}
    rng = np.random.default_rng(0)
    xs = [
        {keys[j]: 1.0 for j in rng.choice(d, 10, replace=False)}
        for _ in range(n + warm)
    ]
    models = {
        "LinearRegression": LinearRegression(AdaGrad(), feature_keys=keys),
        "LogisticRegression": LogisticRegression(AdaGrad(), feature_keys=keys),
        "FMClassifier (k=4)": FMClassifier(AdaGrad(), k=4, feature_keys=keys),
        "FwFMClassifier (k=4, 10 fields)": FwFMClassifier(
            AdaGrad(), fields, k=4, feature_keys=keys
        ),
        "HOFMClassifier (degree 3, k=2)": HOFMClassifier(
            AdaGrad(), m=3, k=2, feature_keys=keys
        ),
    }
    out = {}
    for name, model in models.items():

        def call(i, model=model):
            model.predict_one(xs[i])
            model.learn_one(xs[i], i % 2)

        out[name] = timed(call, n, warm)
        out[name]["sparse"] = bool(model.is_sparse)
    return out


def robot():
    """The robot-side functions, on fixed shapes."""
    import jax
    import jax.numpy as jnp

    from dense_armor.core.robot.control.cbf_filter import cbf_safety_filter
    from dense_armor.core.robot.control.kinematic_controller import (
        kinematic_tracking_controller,
    )
    from dense_armor.core.robot.control.rate_limiter import rate_limited_follower
    from dense_armor.dynamics.urdf_dynamics import RigidBodyModel

    n, warm = (200, 20) if SMOKE else (100_000, 1000)
    rng = np.random.default_rng(0)
    command = rng.normal(size=9)
    q, q_ref, qd = (rng.normal(size=9) for _ in range(3))
    model = RigidBodyModel(os.path.join(ROOT, "test", "fixtures", "urdf", "panda.urdf"))
    mass, gravity = jax.jit(model.mass_matrix), jax.jit(model.gravity_forces)
    pose = jnp.zeros(model.n)
    n_model = (100, 10) if SMOKE else (10_000, 100)
    return {
        "rate_limited_follower (9 values)": timed(
            lambda i: rate_limited_follower(command, 1.0, 1.0), n, warm
        ),
        "cbf_safety_filter": timed(
            lambda i: cbf_safety_filter(0.0, 1.0, 2.0, 0.5), n, warm
        ),
        "kinematic_tracking_controller (9 joints)": timed(
            lambda i: np.asarray(kinematic_tracking_controller(q, q_ref, qd, 2.0)),
            *((200, 20) if SMOKE else (10_000, 100)),
        ),
        "RigidBodyModel.mass_matrix (panda, jit)": timed(
            lambda i: np.asarray(mass(pose)), *n_model
        ),
        "RigidBodyModel.gravity_forces (panda, jit)": timed(
            lambda i: np.asarray(gravity(pose)), *n_model
        ),
    }


for section, function in (("sparse_models", sparse_models), ("robot", robot)):
    try:
        res[section] = function()
    except Exception:
        res["errors"][section] = traceback.format_exc()[-600:]
    _save()
    print(section, "done", flush=True)

try:
    from importlib.metadata import version

    res["versions"]["dense_armor"] = version("dense-armor")
except Exception:
    pass
from dense_armor.core.online.drift import adwin as _adwin_module

res["versions"]["compiled_core"] = bool(_adwin_module._FAST)

summary = {}
for key, rows in res["runs"].items():
    fields = rows[0].keys()
    summary[key] = {f: float(np.median([r[f] for r in rows])) for f in fields}
res["summary_median_over_seeds"] = summary

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print(
    json.dumps(
        {
            k: res.get(k)
            for k in (
                "machine",
                "versions",
                "summary_median_over_seeds",
                "sparse_models",
                "robot",
                "errors",
            )
        },
        indent=1,
    )
)
sys.exit(1 if res["errors"] else 0)
