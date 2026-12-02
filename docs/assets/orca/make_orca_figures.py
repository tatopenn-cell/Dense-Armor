"""The figures of the Orca pages, drawn with the library itself.

Run from the repo root:
    python docs/assets/orca/make_orca_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca

HERE = Path(__file__).parent
GREY, BLUE, RED, ORANGE, GREEN = "#8a8f98", "#2f6fdb", "#d6453d", "#e08a1e", "#2a9d6f"
COLOR = {"clean": GREY, "deviating": ORANGE, "spike": RED, "regime": BLUE, "limit": RED, "unknown": GREEN}


def frame(w=9.0, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


def paint(ax, x, labels):
    ax.plot(x, color=GREY, lw=1.0, zorder=1)
    for name in ("deviating", "spike", "regime", "limit"):
        idx = [i for i, l in enumerate(labels) if l == name]
        if idx:
            ax.scatter(idx, x[idx], s=14, color=COLOR[name], label=name, zorder=3)
    ax.legend(frameon=False, loc="upper left", ncol=4, fontsize=8)


def label_fig():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    x[200] = 12.0
    x[250:] += 4.0
    g = Orca()
    labs = [g.label(float(v)) for v in x]
    fig, ax = frame()
    ax.plot(x, color=GREY, lw=1.0, zorder=1)
    wait = [i for i, l in enumerate(labs) if l == "deviating"]
    ax.scatter(wait, x[wait], s=12, color=ORANGE, zorder=3, label="deviating (waiting for the verdict)")
    for i, name in g.episodes:
        ax.axvline(i, color=COLOR[name], lw=1.6, alpha=0.8, label=f"{name}, episode begun at {i}")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_xlabel("sample")
    ax.set_ylabel("value")
    ax.set_title("A spike at 200 and a new level from 250: the verdicts of Orca")
    fig.tight_layout()
    fig.savefig(HERE / "label.png")
    plt.close(fig)


def limit_fig():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    x[200] = 12.0
    g = Orca(limits=BandGuard(-5.0, 5.0))
    labs = [g.label(float(v)) for v in x]
    fig, ax = frame()
    ax.axhspan(-5, 5, color=GREEN, alpha=0.12, lw=0)
    paint(ax, x, labs)
    ax.set_xlabel("sample")
    ax.set_ylabel("value")
    ax.set_title("A limit between -5 and 5: the value at 200 is outside, and the label is limit")
    fig.tight_layout()
    fig.savefig(HERE / "limit.png")
    plt.close(fig)


def model_fig():
    rng = np.random.default_rng(0)
    ref = np.sin(np.linspace(0, 6, 200))[None, :] + 0.01 * rng.standard_normal((4, 200))
    x = ref.copy()
    x[0, 50] = 999.0
    g = Orca(min_free_ram_percentage=0.05)
    y = g.protect_and_forward(lambda z: 2.0 * z, x, x_reference=ref)
    fig, ax = frame()
    ax.plot(2.0 * ref[0], color=GREY, lw=1.0, label="model on the clean reference")
    ax.plot(y[0], color=BLUE, lw=1.2, label="output of the model after Orca")
    ax.scatter([50], [y[0, 50]], s=22, color=RED, zorder=3, label="sample 50 (the input was 999)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_xlabel("sample")
    ax.set_ylabel("output")
    ax.set_title("The model never sees the 999: its output stays next to twice the clean value")
    fig.tight_layout()
    fig.savefig(HERE / "model.png")
    plt.close(fig)


def channels_fig():
    rng = np.random.default_rng(0)
    v = 0.5 + 0.1 * rng.standard_normal(3000)
    tau = 2 * v + 0.05 * rng.standard_normal(3000)
    cur = np.where(np.arange(3000) >= 2000, 1.95, 1.5) * tau + 0.05 * rng.standard_normal(3000)
    g = Orca(features=["v", "tau", "cur"])
    for k in range(3000):
        g.update({"v": float(v[k]), "tau": float(tau[k]), "cur": float(cur[k])})
    fig, (a, b) = plt.subplots(2, 1, figsize=(9.0, 4.6), dpi=150, sharex=True)
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    a.plot(v, lw=0.6, label="v")
    a.plot(tau, lw=0.6, label="tau")
    a.plot(cur, lw=0.6, label="cur")
    a.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    a.set_title("No channel moves by itself")
    b.plot(cur / tau, color=GREY, lw=0.5)
    b.axvline(2000, color=ORANGE, lw=1.0, ls="--", label="the relation changes at 2000")
    for i, name in g.episodes:
        b.axvline(i, color=COLOR[name], lw=1.4, label=f"{name}: the episode begins at {i} (an estimate)")
    b.axvline(2005, color=GREEN, lw=1.0, label="the verdict is given at 2005")
    b.legend(frameon=False, fontsize=8, loc="lower left")
    b.set_ylim(0.5, 2.5)
    b.set_title("The relation cur / tau changes, and Orca gives a verdict 5 samples later")
    b.set_xlabel("sample")
    fig.tight_layout()
    fig.savefig(HERE / "channels.png")
    plt.close(fig)


def valve_fig():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    x[200] = 12.0
    g = Orca()
    sc, fl = [], []
    for v in x:
        out = g.update(float(v))
        sc.append(float(out["pressure_score"]))
        fl.append(float(out["pressure_flag"]))
    sc = np.array(sc)
    fig, ax = frame()
    ax.plot(np.nan_to_num(sc), color=BLUE, lw=1.0)
    ax.axhline(8.0, color=RED, lw=1.0, ls="--", label="threshold of the valve (8.0)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlabel("sample")
    ax.set_ylabel("pressure")
    ax.set_title("The pressure of each sample: the value at 200 goes above the threshold")
    fig.tight_layout()
    fig.savefig(HERE / "valve.png")
    plt.close(fig)


def segments_fig():
    rng = np.random.default_rng(0)
    x = 120.0 + rng.normal(0, 0.5, 300)
    x[150:153] = 0.0
    x[250:] = 140.0
    lab, dev, unc = Orca().classify_segments(x)
    fig, ax = frame()
    paint(ax, x, list(lab))
    ax.set_xlabel("sample")
    ax.set_ylabel("value")
    ax.set_title("Three samples that fall to 0 and return are a spike; the jump to 140 that stays is a regime")
    fig.tight_layout()
    fig.savefig(HERE / "segments.png")
    plt.close(fig)


if __name__ == "__main__":
    label_fig()
    limit_fig()
    model_fig()
    channels_fig()
    valve_fig()
    segments_fig()
    print("wrote", sorted(p.name for p in HERE.glob("*.png")))
