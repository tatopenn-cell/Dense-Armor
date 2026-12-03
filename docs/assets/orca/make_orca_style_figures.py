"""The figures of the Orca pages in the style of the library, drawn with the library itself.

Label page: the series with the verdicts of Orca (a spike at 200 and a level that moves at 250), and a surface
of the rule of the verdict: for a level that moves by `shift` standard deviations and stays, how often the rule
calls it a `regime`, for 6 values of the threshold `c`. For each cell 200 seeded draws of the baseline (60
values) and of the 5 values after the alarm.

Run from the repo root:
    python docs/assets/orca/make_orca_style_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dense_armor.core.graph.decision import MedianZRule
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca
from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis

HERE = Path(__file__).resolve().parent
BG, GRID = "#0b1118", "#26364a"
INK, MUTED = "#e8fbff", "#8fa3b8"
CYAN, ORANGE, PINK = "#3ec6e8", "#ffa21f", "#ff2d87"
CMAP = LinearSegmentedColormap.from_list("s", [CYAN, "#6a5acd", PINK])
SHIFTS = np.linspace(0.5, 4.0, 8)
CS = np.linspace(0.5, 3.0, 6)
DRAWS = 200


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.5, alpha=0.6)


def titles(fig, title, subtitle):
    fig.text(0.05, 0.955, title, fontsize=21, fontweight="bold", color=INK)
    fig.text(0.05, 0.915, subtitle, fontsize=11.5, color=CYAN)


def series_fig():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    x[200] = 12.0
    x[250:] += 4.0
    g = Orca()
    labs = [g.label(float(v)) for v in x]
    fig = plt.figure(figsize=(12, 5.6))
    ax = fig.add_axes([0.07, 0.12, 0.9, 0.68])
    style(ax)
    fig.patch.set_facecolor(BG)
    ax.plot(x, color=MUTED, lw=1.1, zorder=1)
    wait = [i for i, l in enumerate(labs) if l == "deviating"]
    ax.scatter(wait, x[wait], s=26, color=ORANGE, zorder=3, label="deviating: waiting for the verdict")
    colors = {"spike": PINK, "regime": CYAN}
    for i, name in g.episodes:
        ax.axvline(i, color=colors[name], lw=2.2, label=f"{name}: the episode begins at {i}")
    ax.set_xlabel("sample", color=CYAN)
    ax.set_ylabel("value", color=CYAN)
    leg = ax.legend(frameon=False, loc="upper left", fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK)
    titles(fig, "One label for each sample", "a spike at 200 and a level that moves from 250: the verdicts of Orca on 300 samples")
    fig.savefig(HERE / "label_series.png", dpi=150, facecolor=BG)
    plt.close(fig)


def rule_grid():
    Z = np.zeros((len(CS), len(SHIFTS)))
    for a, c in enumerate(CS):
        rule = MedianZRule(k=5, c=float(c))
        for b, sh in enumerate(SHIFTS):
            r = np.random.default_rng(1000 * a + b)
            hit = 0
            for _ in range(DRAWS):
                before = r.normal(0, 1, 60)
                after = r.normal(sh, 1, 5)
                hit += rule.verdict(before, after) == "regime"
            Z[a, b] = hit / DRAWS
    return Z


def rule_fig():
    Z = rule_grid()
    X, Y = np.meshgrid(SHIFTS, CS)
    fig = plt.figure(figsize=(12, 8.2))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(top=0.93, bottom=0.0, left=-0.05, right=1.05)
    ax.set_facecolor(BG)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.07, 0.10, 0.14, 1.0))
        axis._axinfo["grid"]["color"] = GRID
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect((1.35, 1.2, 0.7), zoom=1.1)
    ax.set_xlabel("shift of the level (standard deviations)", color=CYAN, labelpad=8)
    ax.set_ylabel("threshold c", color=CYAN, labelpad=8)
    ax.set_zlabel("share called regime", color=CYAN, labelpad=6)
    ax.tick_params(colors=MUTED, labelsize=8)
    titles(fig, "The verdict rule: regime or spike", "a level that moves and stays, 200 draws for each cell, 5 samples after the alarm, 60 before it")
    ax.plot_surface(X, Y, Z, facecolors=CMAP(np.clip(1 - Z, 0, 1)), rstride=1, cstride=1, linewidth=0, antialiased=False, alpha=0.93)
    ax.set_zlim(0, 1)
    fig.savefig(HERE / "label_rule_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return Z




def new2d(title, subtitle, w=12, h=5.6):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.07, 0.12, 0.9, 0.68])
    style(ax)
    titles(fig, title, subtitle)
    return fig, ax


def legend(ax, loc="upper left"):
    leg = ax.legend(frameon=False, loc=loc, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK)


def new3d(title, subtitle, labels, w=12, h=8.2, view=(24, -58)):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(top=0.93, bottom=0.0, left=-0.05, right=1.05)
    ax.set_facecolor(BG)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.07, 0.10, 0.14, 1.0))
        axis._axinfo["grid"]["color"] = GRID
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_box_aspect((1.35, 1.2, 0.7), zoom=1.1)
    ax.set_xlabel(labels[0], color=CYAN, labelpad=8)
    ax.set_ylabel(labels[1], color=CYAN, labelpad=8)
    ax.set_zlabel(labels[2], color=CYAN, labelpad=6)
    ax.tick_params(colors=MUTED, labelsize=8)
    titles(fig, title, subtitle)
    return fig, ax


def surface(ax, X, Y, Z, flip=True):
    zn = (Z - Z.min()) / (np.ptp(Z) or 1)
    ax.plot_surface(X, Y, Z, facecolors=CMAP(1 - zn if flip else zn), rstride=1, cstride=1, linewidth=0, antialiased=False, alpha=0.93)


def limit_figs():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    x[200] = 12.0
    g = Orca(limits=BandGuard(-5.0, 5.0))
    labs = [g.label(float(v)) for v in x]
    fig, ax = new2d("A limit wins over every opinion", "a band between -5 and 5: the value at 200 is outside it and its label is limit")
    ax.axhspan(-5, 5, color=CYAN, alpha=0.10, lw=0)
    ax.axhline(5, color=CYAN, lw=1.2, ls="--")
    ax.axhline(-5, color=CYAN, lw=1.2, ls="--")
    ax.plot(x, color=MUTED, lw=1.1, zorder=1)
    for name, col in (("deviating", ORANGE), ("limit", PINK)):
        idx = [i for i, l in enumerate(labs) if l == name]
        ax.scatter(idx, x[idx], s=36, color=col, zorder=3, label=name)
    ax.set_xlabel("sample", color=CYAN)
    ax.set_ylabel("value", color=CYAN)
    legend(ax)
    fig.savefig(HERE / "limit_series.png", dpi=150, facecolor=BG)
    plt.close(fig)
    levels, halves = np.arange(0, 9, 1.0), np.arange(2, 9, 1.0)
    Z = np.zeros((len(halves), len(levels)))
    for a, h in enumerate(halves):
        for b, lv in enumerate(levels):
            r = np.random.default_rng(10 * a + b)
            v = np.concatenate([r.normal(0, 1, 100), r.normal(lv, 1, 60)])
            g = Orca(limits=BandGuard(-h, h), pressure=False)
            labs = [g.label(float(t)) for t in v]
            Z[a, b] = np.mean([l == "limit" for l in labs[100:]])
    X, Y = np.meshgrid(levels, halves)
    fig, ax = new3d("Where the limit decides", "a level that moves and stays, 60 samples after 100 clean ones, one seeded series for each cell", ("new level", "half-width of the band", "share labelled limit"))
    surface(ax, X, Y, Z)
    ax.set_zlim(0, 1)
    fig.savefig(HERE / "limit_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return Z


def model_figs():
    rng = np.random.default_rng(0)
    ref = np.sin(np.linspace(0, 6, 200))[None, :] + 0.01 * rng.standard_normal((4, 200))
    x = ref.copy()
    x[0, 50] = 999.0
    g = Orca(min_free_ram_percentage=0.05)
    y = g.protect_and_forward(lambda z: 2.0 * z, x, x_reference=ref)
    fig, ax = new2d("The model never sees the 999", "first row of the batch: the output of the model after Orca stays next to twice the clean reference")
    ax.plot(2.0 * ref[0], color=MUTED, lw=1.4, label="model on the clean reference")
    ax.plot(y[0], color=CYAN, lw=1.4, ls="--", label="output after Orca")
    ax.scatter([50], [y[0, 50]], s=60, color=PINK, zorder=3, label="sample 50 (the input was 999)")
    ax.set_xlabel("sample", color=CYAN)
    ax.set_ylabel("output", color=CYAN)
    legend(ax, "lower left")
    fig.savefig(HERE / "model_series.png", dpi=150, facecolor=BG)
    plt.close(fig)
    raw = np.abs(2.0 * x - 2.0 * ref)
    out = np.abs(y - 2.0 * ref)
    fig = plt.figure(figsize=(14, 7))
    fig.patch.set_facecolor(BG)
    titles(fig, "The error of the output, row by row", "left: the model alone, a tower of 1996 at (0, 50); right: the same model behind Orca")
    T, R = np.meshgrid(np.arange(200), np.arange(4))
    for k, (Z, name) in enumerate(((raw, "without Orca"), (out, "with Orca"))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.set_facecolor(BG)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.07, 0.10, 0.14, 1.0))
            axis._axinfo["grid"]["color"] = GRID
        ax.view_init(elev=26, azim=-62)
        ax.set_box_aspect((1.5, 0.8, 0.7))
        ax.set_xlabel("sample", color=CYAN)
        ax.set_ylabel("row", color=CYAN)
        ax.set_zlabel("absolute error", color=CYAN)
        ax.set_title(name, color=INK, fontsize=13)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_yticks([0, 1, 2, 3])
        surface(ax, T, R, Z, flip=False)
        ax.set_zlim(0, 2000 if k == 0 else 2000)
    fig.subplots_adjust(top=0.85, bottom=0.02, left=0.0, right=1.0, wspace=0.0)
    fig.savefig(HERE / "model_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return float(raw.max()), float(out.max())


def channels_figs():
    rng = np.random.default_rng(0)
    v = 0.5 + 0.1 * rng.standard_normal(3000)
    tau = 2 * v + 0.05 * rng.standard_normal(3000)
    cur = np.where(np.arange(3000) >= 2000, 1.95, 1.5) * tau + 0.05 * rng.standard_normal(3000)
    g = Orca(features=["v", "tau", "cur"])
    for k in range(3000):
        g.update({"v": float(v[k]), "tau": float(tau[k]), "cur": float(cur[k])})
    fig, ax = new2d("No channel moves by itself", "the ratio of the current to the torque changes at 2000, and Orca gives its verdict at 2005")
    ax.plot(cur / tau, color=MUTED, lw=0.6)
    ax.axvline(2000, color=ORANGE, lw=1.4, ls="--", label="the relation changes at 2000")
    ax.axvline(2005, color=CYAN, lw=2.0, label="the verdict, at 2005")
    for i, name in g.episodes:
        ax.axvline(i, color=PINK, lw=1.8, label=f"{name}: the episode begins at {i} (an estimate)")
    ax.set_ylim(0.5, 2.5)
    ax.set_xlabel("sample", color=CYAN)
    ax.set_ylabel("current / torque", color=CYAN)
    legend(ax, "lower left")
    fig.savefig(HERE / "channels_series.png", dpi=150, facecolor=BG)
    plt.close(fig)
    m = OnlineRobustMahalanobis()
    for k in range(1000):
        m.learn_one({"tau": float(tau[k]), "cur": float(cur[k])})
    gt = np.linspace(tau.min() - 0.1, tau.max() + 0.1, 40)
    gc = np.linspace(cur.min() - 0.3, cur.max() + 0.6, 40)
    A, B = np.meshgrid(gt, gc)
    Z = np.array([[m.score_one({"tau": float(a), "cur": float(b)}) for a in gt] for b in gc])
    fig, ax = new3d("The distance of the whole sample", "the bowl fitted on the first 1000 samples; before the change the points sit in it, after it they leave it", ("torque", "current", "distance"), view=(28, -62))
    ax.plot_surface(A, B, np.minimum(Z, 14), facecolors=CMAP(np.clip(np.minimum(Z, 14) / 14, 0, 1)), rstride=1, cstride=1, linewidth=0, antialiased=False, alpha=0.55)
    for sl, col, nm in ((slice(1000, 2000), CYAN, "before the change"), (slice(2000, 3000), ORANGE, "after the change")):
        zz = np.array([m.score_one({"tau": float(a), "cur": float(b)}) for a, b in zip(tau[sl][::10], cur[sl][::10])])
        ax.scatter(tau[sl][::10], cur[sl][::10], np.minimum(zz, 14), s=9, color=col, label=nm, depthshade=False)
    ax.set_zlim(0, 14)
    leg = ax.legend(frameon=False, loc="upper right")
    for t in leg.get_texts():
        t.set_color(INK)
    fig.savefig(HERE / "channels_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return g.episodes


def valve_figs():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 300)
    x[200] = 12.0
    g = Orca()
    sc = []
    for t in x:
        sc.append(float(g.update(float(t))["pressure_score"]))
    sc = np.nan_to_num(np.array(sc))
    fig, ax = new2d("The pressure of each sample", "only the value at 200 goes above the threshold of the valve")
    ax.plot(sc, color=CYAN, lw=1.3)
    ax.axhline(8.0, color=PINK, lw=1.6, ls="--", label="threshold of the valve (8.0)")
    ax.set_xlabel("sample", color=CYAN)
    ax.set_ylabel("pressure", color=CYAN)
    legend(ax)
    fig.savefig(HERE / "valve_series.png", dpi=150, facecolor=BG)
    plt.close(fig)
    s1, s2 = np.linspace(0.3, 3.0, 28), np.linspace(0.3, 3.0, 28)
    X, Y = np.meshgrid(s1, s2)
    Z = 1.0 / np.sqrt(1 / X**2 + 1 / Y**2 + 1 / 0.8**2 + 1 / 2.0**2)
    fig, ax = new3d("The scale that the valve builds", "combined scale of four estimates; the first two scales move, the other two are 0.8 and 2.0", ("scale of the first estimate", "scale of the second estimate", "combined scale"))
    surface(ax, X, Y, Z, flip=False)
    fig.savefig(HERE / "valve_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return float(Z.max())


def segments_figs():
    rng = np.random.default_rng(0)
    x = 120.0 + rng.normal(0, 0.5, 300)
    x[150:153] = 0.0
    x[250:] = 140.0
    lab, _, _ = Orca().classify_segments(x)
    fig, ax = new2d("Three samples that fall are a spike, a jump that stays is a regime", "a level of 120, three samples at 0 from 150, and a jump to 140 from 250")
    ax.plot(x, color=MUTED, lw=1.1, zorder=1)
    for name, col in (("spike", PINK), ("regime", CYAN)):
        idx = [i for i, l in enumerate(lab) if l == name]
        ax.scatter(idx, x[idx], s=26, color=col, zorder=3, label=name)
    ax.set_xlabel("sample", color=CYAN)
    ax.set_ylabel("value", color=CYAN)
    legend(ax, "lower left")
    fig.savefig(HERE / "segments_series.png", dpi=150, facecolor=BG)
    plt.close(fig)
    lens, deps = [1, 3, 6, 10, 14, 18, 22, 30], [5.0, 20.0, 60.0, 120.0]
    Z = np.zeros((len(deps), len(lens)))
    for b, d in enumerate(deps):
        for a, n in enumerate(lens):
            r = np.random.default_rng(100 * b + a)
            y = 120.0 + r.normal(0, 0.5, 300)
            y[150:150 + n] -= d
            l2, _, _ = Orca().classify_segments(y)
            Z[b, a] = np.mean(l2[150:150 + n] == "spike")
    X, Y = np.meshgrid(lens, deps)
    fig, ax = new3d("How long is a spike", "a drop that returns, one seeded series for each cell: the share of its samples labelled spike", ("length of the drop (samples)", "depth of the drop", "share labelled spike"))
    surface(ax, X, Y, Z)
    ax.set_zlim(0, 1)
    fig.savefig(HERE / "segments_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return Z


def choose_fig():
    from dense_armor.core.online.drift.page_hinkley import PageHinkley

    ths = [5.0, 10.0, 20.0, 30.0, 50.0, 80.0, 120.0]
    dls = [0.001, 0.005, 0.02, 0.05, 0.1, 0.2, 0.5]
    Z = np.zeros((len(dls), len(ths)))
    for b, dl in enumerate(dls):
        for a, th in enumerate(ths):
            ok = 0
            for seed in range(40):
                r = np.random.default_rng(seed)
                x = np.concatenate([r.normal(0, 1, 100), r.normal(2.0, 1, 100)])
                d = PageHinkley(delta=dl, threshold=th)
                first = None
                for i, v in enumerate(x):
                    d.update(float(v))
                    if d.drift_detected:
                        first = i
                        break
                ok += first is not None and 100 <= first < 160
            Z[b, a] = ok / 40
    X, Y = np.meshgrid(np.arange(len(ths)), np.arange(len(dls)))
    fig, ax = new3d("Choose the drift detector", "PageHinkley on a level that moves by 2 and stays: the share of series with the first alarm within 60 samples after it and none before", ("threshold", "delta", "right alarm"))
    ax.set_xticks(range(len(ths)))
    ax.set_xticklabels([str(int(t)) for t in ths])
    ax.set_yticks(range(len(dls)))
    ax.set_yticklabels([str(d) for d in dls])
    surface(ax, X, Y, Z)
    ax.set_zlim(0, 1)
    fig.savefig(HERE / "choose_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return ths, dls, Z


if __name__ == "__main__":
    import sys

    which = sys.argv[1:] or ["label", "limit", "model", "channels", "valve", "segments", "choose"]
    if "label" in which:
        series_fig()
        rule_fig()
    if "limit" in which:
        print("limit", np.round(limit_figs(), 2).tolist())
    if "model" in which:
        print("model", model_figs())
    if "channels" in which:
        print("channels", channels_figs())
    if "valve" in which:
        print("valve", valve_figs())
    if "choose" in which:
        ths, dls, Z = choose_fig()
        print("choose", ths, dls)
        print(np.round(Z, 2).tolist())
    if "segments" in which:
        print("segments", np.round(segments_figs(), 2).tolist())
