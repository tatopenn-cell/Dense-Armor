"""The two figures at the top of the OneClassSGD page, drawn with the library itself.

The 3D surface counts the crash days that the detector places outside its boundary (score above 0), out of 100, for 8 values
of gamma and 8 values of nu, after learning 500 normal days; each point is the mean of 4 seeded runs. The finance figure is
the same stream as the finance example of the page: the scores of 100 normal days and of 100 crash days. The numbers printed
here are the ones written in the page.

Run from the repo root:
    python docs/assets/ocsvm/make_ocsvm_3d.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dense_armor.core.online.anomaly.ocsvm import OneClassSGD

HERE = Path(__file__).resolve().parent
BG, GRID = "#0b1118", "#26364a"
INK, MUTED = "#e8fbff", "#8fa3b8"
CYAN, ORANGE, PINK, GREY = "#3ec6e8", "#ffa21f", "#ff2d87", "#8fa3b8"
CMAP = LinearSegmentedColormap.from_list("s", [CYAN, "#6a5acd", PINK])


def stream(seed):
    rng = np.random.default_rng(seed)

    def day(crash):
        if crash:
            return {"ret": float(rng.normal(-3.0, 1.5)), "vol": float(rng.normal(1.5, 0.3))}
        return {"ret": float(rng.normal(0.05, 0.8)), "vol": float(rng.normal(0.0, 0.3))}

    return day


def crash_days_outside(gamma, nu, seed):
    day = stream(seed)
    det = OneClassSGD(n_features_rff=64, nu=nu, gamma=gamma, n_init=50, seed=seed)
    for _ in range(500):
        det.learn_one(day(False))
    return sum(det.score_one(day(True)) > 0.0 for _ in range(100))


def surface(Z, xs, ys, name, title, subtitle, xl, yl, zl):
    X, Y = np.meshgrid(xs, ys)
    fig = plt.figure(figsize=(12, 8.2))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(top=0.93, bottom=0.0, left=-0.05, right=1.05)
    ax.set_facecolor(BG)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.07, 0.10, 0.14, 1.0))
        axis._axinfo["grid"]["color"] = GRID
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect((1.35, 1.2, 0.7), zoom=1.1)
    ax.set_xlabel(xl, color=CYAN, labelpad=8)
    ax.set_ylabel(yl, color=CYAN, labelpad=8)
    ax.set_zlabel(zl, color=CYAN, labelpad=6)
    ax.tick_params(colors=MUTED, labelsize=8)
    fig.text(0.05, 0.955, title, fontsize=21, fontweight="bold", color=INK)
    fig.text(0.05, 0.915, subtitle, fontsize=11.5, color=CYAN)
    top = float(Z.max()) or 1.0
    ax.plot_surface(X, Y, Z, facecolors=CMAP(np.clip(Z / top, 0, 1)), rstride=1, cstride=1, linewidth=0, antialiased=False, alpha=0.93)
    ax.set_zlim(0, max(top, 100.0))
    fig.savefig(HERE / f"{name}_3d.png", dpi=150, facecolor=BG)
    plt.close(fig)


def main():
    gammas = np.linspace(0.1, 2.0, 8)
    nus = np.linspace(0.02, 0.30, 8)
    Z = np.array([[np.mean([crash_days_outside(float(g), float(n), s) for s in range(4)]) for g in gammas] for n in nus])
    surface(
        Z, gammas, nus, "ocsvm", "OneClassSGD: the boundary",
        "crash days placed outside the boundary, out of 100, mean of 4 seeded runs, for 8 values of gamma and 8 values of nu",
        "gamma, the width of the kernel", "nu, the expected share of outliers", "crash days outside",
    )
    print("surface min/max", float(Z.min()), float(Z.max()))
    i, j = np.unravel_index(int(Z.argmin()), Z.shape)
    print("lowest cell: gamma", round(float(gammas[j]), 2), "nu", round(float(nus[i]), 2), "->", float(Z[i, j]))
    print("cells at or above 95:", int((Z >= 95).sum()), "of", Z.size, "; at or below 50:", int((Z <= 50).sum()))

    day = stream(0)
    det = OneClassSGD(n_features_rff=64, nu=0.05, n_init=50, seed=0)
    for _ in range(500):
        det.learn_one(day(False))
    ok = np.array([det.score_one(day(False)) for _ in range(100)])
    cr = np.array([det.score_one(day(True)) for _ in range(100)])
    print(f"normal days  {np.median(ok):+.4f}")
    print(f"crash days   {np.median(cr):+.4f}")
    print("normal days outside", int((ok > 0).sum()), " crash days outside", int((cr > 0).sum()))

    fig, ax = plt.subplots(figsize=(12, 6.2))
    fig.subplots_adjust(top=0.90, bottom=0.12, left=0.08, right=0.97)
    ax.set_facecolor(BG)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_xlabel("score: distance from the boundary (negative inside, positive outside)", color=CYAN)
    ax.set_ylabel("days", color=CYAN)
    fig.text(0.05, 0.95, "OneClassSGD: normal days and crash days", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.05, 0.915, "100 normal days in cyan, 100 crash days in pink, after learning 500 normal days; the orange line is the boundary at 0", fontsize=11, color=CYAN)
    bins = np.linspace(min(ok.min(), cr.min()), max(ok.max(), cr.max()), 40)
    ax.hist(ok, bins=bins, color=CYAN, alpha=0.8, label="normal days")
    ax.hist(cr, bins=bins, color=PINK, alpha=0.8, label="crash days")
    ax.axvline(0.0, color=ORANGE, lw=1.6)
    ax.legend(facecolor=BG, labelcolor=INK)
    fig.savefig(HERE / "ocsvm_finance.png", dpi=150, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main()
