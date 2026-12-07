"""Build every figure in the paper from the JSON written by the experiment scripts.

The look follows the figures4papers house style (github.com/ChenLiu-1996/
figures4papers): Helvetica/Arial sans-serif type, top and right spines removed,
heavy axes, frameless legends, no grid, black-edged bars with values printed on
them, and one semantic palette throughout: blue for the proposed method, red
for baselines and contrasts, green for the reference, neutral grey for
background. Every line series also carries a distinct marker.

Run:  python scripts/make_figures.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(ROOT, "results", "tables")
FIGS = os.path.join(ROOT, "results", "figures")

C = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "grey": "#767676", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
}
# categorical order for stations and line series
PALETTE = [C["blue_main"], C["red_strong"], C["teal"], C["violet"],
           C["grey"], C["green_3"]]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#000000", "#4D4D4D", C["neutral"]
EDGE = dict(edgecolor="black", linewidth=1.2)


def style():
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "font.family": ["Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.linewidth": 1.8,
        "xtick.major.width": 1.8, "ytick.major.width": 1.8,
        "xtick.major.size": 5, "ytick.major.size": 5,
        "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
        "axes.grid": False, "axes.axisbelow": True,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "legend.frameon": False, "lines.linewidth": 2.4, "lines.markersize": 6.5,
        "hist.bins": 18, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def load(name):
    p = os.path.join(TABLES, name)
    if not os.path.exists(p):
        print(f"  skip {name} (run the matching experiment first)")
        return None
    with open(p) as fh:
        return json.load(fh)


def save(fig, name):
    # Suppressing CreationDate makes the PDF byte-reproducible, so a rebuild
    # from unchanged results produces no diff and a real change is visible.
    fig.savefig(os.path.join(FIGS, name), metadata={"CreationDate": None})
    plt.close(fig)
    print(f"  {name}")


# ---------------------------------------------------------------------------
# 0. the decision, and why the objective is not additive (schematics)
# ---------------------------------------------------------------------------

def fig0_concept():
    """The decision: one terminal, several candidate stations, two costs.

    A shaded Earth limb, the orbit, the satellite and its active beam, the
    angle the gimbal traverses for a handover, a cloud standing for the hidden
    line-of-sight state, and under every station its finite-key block against
    the threshold.  Numbered callouts tie the ingredients to the model.
    """
    from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch,
                                    FancyBboxPatch, Polygon, Rectangle, Wedge)

    fig, ax = plt.subplots(figsize=(12.0, 6.5))
    ax.set_aspect("equal")
    ax.axis("off")
    XL, XR, YB, YT = -36.0, 36.0, -14.0, 25.0
    R = 150.0

    def gy(x):                                          # ground height at x
        return np.sqrt(R * R - np.asarray(x, float) ** 2) - R

    # --- Earth: vertical gradient under the limb, thin atmosphere -------------
    xx, yy = np.meshgrid(np.linspace(XL, XR, 600), np.linspace(YB, 0.5, 200))
    depth = np.clip((gy(xx) - yy) / 12.0, 0, 1)[..., None]
    rim = np.array([0.867, 0.953, 0.871])               # green_1
    deep = np.array([0.667, 0.863, 0.663])              # green_2
    rgba = np.dstack([rim * (1 - depth) + deep * depth,
                      (yy <= gy(xx)).astype(float)])
    ax.imshow(rgba, extent=(XL, XR, YB, 0.5), origin="lower", zorder=1,
              interpolation="bilinear")
    xs = np.linspace(XL, XR, 400)
    for k, a in enumerate((0.22, 0.13, 0.06)):
        ax.plot(xs, gy(xs) + 0.4 * (k + 1), color=C["blue_secondary"], lw=5,
                alpha=a, zorder=1, solid_capstyle="butt")
    ax.plot(xs, gy(xs), color="black", lw=2.6, zorder=2)

    # --- orbit ----------------------------------------------------------------
    xo = np.linspace(-35.0, 31.0, 300)
    yo = gy(xo) * 1.1 + 16.4
    ax.plot(xo, yo, color=C["grey"], lw=1.8, ls=(0, (6, 4)), zorder=2)
    ax.add_patch(FancyArrowPatch((xo[-6], yo[-6]), (xo[-1] + 1.4, yo[-1] - 0.25),
                                 arrowstyle="-|>", mutation_scale=22,
                                 color=C["grey"], lw=1.8, zorder=2))
    ax.text(26.5, yo[-1] + 2.3, "direction of travel", color=MUTED,
            fontsize=11, ha="center", va="bottom")
    ax.text(-27.5, 16.2, "sun-synchronous orbit, 500 km", color=MUTED,
            fontsize=11.5, ha="center", va="bottom", rotation=7)

    sx_ = {"Hanle": -21.0, "Dehradun": -12.5, "Nainital": -4.0,
           "Bengaluru": 17.5, "Kodaikanal": 26.0}
    pos = {k: np.array([x, float(gy(x))]) for k, x in sx_.items()}
    sat = np.array([-9.0, float(gy(-9.0) * 1.1 + 16.4)])
    tip = {k: pos[k] + [0, 1.9] for k in pos}           # top of each dome

    def ang(v):
        return np.degrees(np.arctan2(v[1], v[0]))

    # --- lines of sight ---------------------------------------------------------
    h = tip["Hanle"]
    d = h - sat
    u = d / np.linalg.norm(d)
    q = np.array([-u[1], u[0]])
    for w, a in ((1.5, 0.18), (1.05, 0.30), (0.62, 0.50), (0.25, 0.95)):
        ax.add_patch(Polygon([sat, h + w * q, h - w * q], closed=True,
                             facecolor=C["blue_secondary"], edgecolor="none",
                             alpha=a, zorder=3))
    for k in ("Dehradun", "Nainital"):
        ax.plot(*zip(sat, tip[k]), color=C["grey"], lw=1.8, ls=(0, (4, 3)),
                zorder=3)
    for k in ("Bengaluru", "Kodaikanal"):
        ax.plot(*zip(sat, tip[k]), color=C["red_2"], lw=1.8, ls=(0, (1, 2.2)),
                zorder=3)
    xm = sat + 0.60 * (tip["Bengaluru"] - sat) + [0.6, -0.1]
    ax.plot(*xm, marker="x", ms=16, mew=3.6, color=C["red_strong"], zorder=9)
    ax.text(9.5, 11.6, r"below the 20$\degree$ mask:" "\n"
            "never co-visible with Hanle", color=C["red_strong"], fontsize=11.5,
            ha="left", va="bottom")

    # --- handover: the angle measured at the satellite ---------------------------
    a0, a1 = ang(h - sat), ang(tip["Nainital"] - sat)
    ax.add_patch(Wedge(sat, 5.0, a0, a1, facecolor=C["red_1"], alpha=0.95,
                       edgecolor=C["red_strong"], lw=2.0, zorder=4))
    ax.text(sat[0] + 3.6, sat[1] - 4.3, r"$\Delta\theta$", color=C["red_strong"],
            fontsize=19, ha="center", va="center", zorder=10)
    p0 = sat + 0.58 * (h - sat)
    p1 = sat + 0.62 * (tip["Nainital"] - sat) + [-0.5, 0]
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle="arc3,rad=0.30",
                                 arrowstyle="-|>", mutation_scale=28,
                                 color=C["red_strong"], lw=3.2, zorder=8))

    # --- satellite ----------------------------------------------------------------
    for sx in (-7.4, 1.9):
        ax.add_patch(Rectangle((sat[0] + sx, sat[1] - 0.1), 5.5, 1.5,
                               facecolor=C["blue_main"], edgecolor="black",
                               lw=1.8, zorder=11))
        for i in range(1, 6):
            xg = sat[0] + sx + 5.5 * i / 6
            ax.plot([xg, xg], [sat[1] - 0.1, sat[1] + 1.4], color="white",
                    lw=1.0, zorder=12)
        ax.plot([sat[0] + sx, sat[0] + sx + 5.5], [sat[1] + 0.65] * 2,
                color="white", lw=1.0, zorder=12)
    b0, b1 = sat + 0.3 * u, sat + 2.9 * u
    ax.add_patch(Polygon([b0 + 0.6 * q, b1 + 0.9 * q, b1 - 0.9 * q, b0 - 0.6 * q],
                         closed=True, facecolor=C["grey"], edgecolor="black",
                         lw=1.8, zorder=12))
    ax.add_patch(FancyBboxPatch((sat[0] - 1.9, sat[1] - 0.9), 3.8, 3.1,
                                boxstyle="round,pad=0,rounding_size=0.45",
                                facecolor="#E9E9E9", edgecolor="black", lw=2.0,
                                zorder=13))

    # --- ground stations: dome icons ------------------------------------------------
    for k, xy in pos.items():
        face = (C["blue_secondary"] if k == "Hanle" else
                C["neutral"] if k in ("Bengaluru", "Kodaikanal") else "white")
        ax.add_patch(Rectangle((xy[0] - 1.3, xy[1] - 0.15), 2.6, 0.95,
                               facecolor="white", edgecolor="black", lw=1.8,
                               zorder=14))
        ax.add_patch(Wedge((xy[0], xy[1] + 0.8), 1.3, 0, 180, facecolor=face,
                           edgecolor="black", lw=1.8, zorder=14))
        ax.add_patch(Rectangle((xy[0] - 0.2, xy[1] + 0.8), 0.4, 1.3,
                               facecolor="black", edgecolor="none", zorder=15))

    # --- a cloud on the line of sight to Nainital: the hidden state -----------------
    cc = sat + 0.55 * (tip["Nainital"] - sat) + [2.3, -0.4]
    lobes = ((-1.7, 0.0, 2.9, 1.7), (0.0, 0.6, 3.3, 2.4), (1.8, 0.0, 2.9, 1.7),
             (0.1, -0.45, 5.2, 1.3))
    for dx, dy, w, hh in lobes:
        ax.add_patch(Ellipse(cc + [dx, dy], w, hh, facecolor="white",
                             edgecolor=C["grey"], lw=3.2, zorder=6))
    for dx, dy, w, hh in lobes:
        ax.add_patch(Ellipse(cc + [dx, dy], w, hh, facecolor="white",
                             edgecolor="none", zorder=7))
    ax.text(cc[0] + 3.7, cc[1] - 0.1, "cloud state\nis hidden", color=MUTED,
            fontsize=11, ha="left", va="center", zorder=7)

    # --- finite-key block gauge under every station ----------------------------------
    fill = {"Hanle": 1.3, "Dehradun": 0.5, "Nainital": 0.28,
            "Bengaluru": 0.0, "Kodaikanal": 0.0}
    gw, gh, thr = 2.0, 5.2, 0.62
    for k, xy in pos.items():
        ax.text(xy[0], xy[1] - 0.75, k, ha="center", va="top", fontsize=12.5,
                fontweight="bold", zorder=16)
        g0 = np.array([xy[0] - gw / 2, xy[1] - 3.0 - gh])
        ax.add_patch(Rectangle(g0, gw, gh, facecolor="white", edgecolor="black",
                               lw=1.8, zorder=16))
        f, ok = min(fill[k] * thr, 1.0), fill[k] >= 1.0
        if f > 0:
            ax.add_patch(Rectangle(g0, gw, gh * f, zorder=17, lw=1.4,
                                   facecolor=C["blue_main"] if ok else C["red_2"],
                                   edgecolor="black", hatch=None if ok else "///"))
        ax.plot([g0[0] - 0.55, g0[0] + gw + 0.55], [g0[1] + gh * thr] * 2,
                color=C["red_strong"], lw=2.4, ls=(0, (3, 1.5)), zorder=18)
        lab = r"$\ell>0$" if ok else r"$\ell=0$"
        ax.text(xy[0], g0[1] - 0.45, lab, ha="center", va="top", fontsize=12.5,
                color=C["blue_main"] if ok else C["red_strong"], zorder=18,
                fontweight="bold" if ok else "normal")
    gH = pos["Hanle"]
    ax.text(gH[0] - gw / 2 - 0.9, gH[1] - 3.0 - gh * (1 - thr),
            "threshold\n" r"$n^\ast$", color=C["red_strong"], fontsize=11.5,
            ha="right", va="center", zorder=18, linespacing=1.0)

    # --- numbered callouts -------------------------------------------------------------
    def badge(xy, n, col, r=1.05):
        ax.add_patch(Circle(xy, r, facecolor=col, edgecolor="black", lw=1.6,
                            zorder=22))
        ax.text(xy[0], xy[1] - 0.05, str(n), color="white", fontsize=13,
                fontweight="bold", ha="center", va="center", zorder=23)

    def callout(x, y, w, n, col, title, body, h=5.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, zorder=20,
                                    boxstyle="round,pad=0.25,rounding_size=0.6",
                                    facecolor="white", edgecolor=col, lw=2.2))
        badge((x + 1.15, y + h - 1.15), n, col)
        ax.text(x + 2.7, y + h - 1.15, title, fontsize=12.5, fontweight="bold",
                color=col, ha="left", va="center", zorder=21)
        ax.text(x + 0.35, y + h - 2.55, body, fontsize=11.5, color=INK, ha="left",
                va="top", zorder=21, linespacing=1.35)

    callout(-35.4, 5.0, 15.6, 1, C["blue_main"], "One optical terminal",
            "only the tracked station\nreceives key")
    callout(1.5, 17.6, 21.0, 2, C["red_strong"], "Retargeting dead time",
            r"$T_{\rm re}=\Delta\theta/\omega_{\max}+t_{\rm settle}+t_{\rm acq}$"
            "\nno station receives key", h=6.6)
    callout(1.6, -11.6, 14.0, 3, C["teal"], "Finite-key block",
            "below the threshold:\nzero secret bits")
    badge(sat + 0.40 * (h - sat) + [-2.3, 0.4], 1, C["blue_main"], 0.95)
    badge((p0 + p1) / 2 + [-0.6, -2.9], 2, C["red_strong"], 0.95)
    badge(pos["Nainital"] + [3.3, -5.6], 3, C["teal"], 0.95)

    ax.text(pos["Dehradun"][0], YB + 0.4, "northern cluster", ha="center",
            va="bottom", color=MUTED, fontsize=12, style="italic", zorder=16)
    ax.text((sx_["Bengaluru"] + sx_["Kodaikanal"]) / 2, YB + 0.4, "southern pair",
            ha="center", va="bottom", color=MUTED, fontsize=12, style="italic",
            zorder=16)
    ax.set_xlim(XL, XR)
    ax.set_ylim(YB, YT)
    save(fig, "fig0_concept.pdf")


def fig0b_mechanism():
    """Dead time on the time axis, and the thresholded block per station."""
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(9.6, 6.0), gridspec_kw={"height_ratios": [1, 1.55],
                                                "hspace": 0.42})
    seg = [("Hanle", 0, 150, C["blue_main"]), ("Dehradun", 204, 330, C["teal"]),
           ("Nainital", 384, 470, C["violet"])]
    for i, (nm, t0, t1, c) in enumerate(seg):
        a1.barh(0, t1 - t0, left=t0, height=0.5, color=c, **EDGE, zorder=3)
        a1.text((t0 + t1) / 2, 0, nm, color="white", ha="center", va="center",
                fontsize=12, fontweight="bold", zorder=4)
    for t0, t1 in ((150, 204), (330, 384)):
        a1.barh(0, t1 - t0, left=t0, height=0.5, color="white", hatch="///",
                **EDGE, zorder=3)
        a1.annotate("", xy=(t1 + 8, 0.36), xytext=(t0 - 8, 0.36),
                    arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black",
                                    connectionstyle="arc3,rad=-0.5"))
        a1.text((t0 + t1) / 2, 0.74, "retarget", ha="center", fontsize=11)
        a1.text((t0 + t1) / 2, -0.36, r"dead time $T_{\rm re}$", ha="center",
                va="top", fontsize=11, color=C["red_strong"])
    a1.set_ylim(-0.75, 1.0)
    a1.set_xlim(-5, 490)
    a1.set_yticks([])
    a1.spines["left"].set_visible(False)
    a1.set_xlabel("time within one pass (s)")
    a1.set_title("Contact intervals and the dead time between them")

    names = ["Hanle", "Dehradun", "Nainital"]
    occ = np.array([1.32, 0.52, 0.31])
    cols = [C["blue_main"], C["teal"], C["violet"]]
    for i, (v, c) in enumerate(zip(occ, cols)):
        ok = v >= 1
        a2.bar(i, v, width=0.5, color=c if ok else "white", hatch=None if ok else "xx",
               edgecolor="black" if ok else c, linewidth=1.8, zorder=3)
        a2.bar(i, v, width=0.5, color="none", **EDGE, zorder=4)
        a2.text(i, v + 0.05,
                r"$\ell > 0$" + "\nkey at closure" if ok else
                r"$\ell = 0$" + "\nworth zero secret bits",
                ha="center", va="bottom", fontsize=11.5,
                color=C["blue_main"] if ok else C["red_strong"],
                fontweight="bold" if ok else "normal")
    a2.axhline(1.0, color=C["red_strong"], lw=2.4, ls="--", zorder=5)
    a2.text(2.42, 1.03, r"composable threshold $n^\ast$", color=C["red_strong"],
            ha="right", va="bottom", fontsize=11.5)
    a2.set_xticks(range(3), names)
    a2.set_xlim(-0.6, 2.45)
    a2.set_ylim(0, 1.75)
    a2.set_yticks([0, 0.5, 1.0, 1.5])
    a2.set_ylabel(r"pooled detections $n_{Z,j}\,/\,n^\ast$")
    a2.set_title("One finite-key block per station, processed once per horizon")
    save(fig, "fig0b_mechanism.pdf")


# ---------------------------------------------------------------------------
# 1. co-visibility structure and the handover gate
# ---------------------------------------------------------------------------

def fig1_covisibility():
    d = load("e1_covisibility.json")
    if d is None:
        return
    names = d["stations"]
    P = np.array(d["pair_hours"]["20.0"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0),
                                  gridspec_kw={"width_ratios": [1.25, 1],
                                               "wspace": 0.55})
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "house_blue", ["#FFFFFF", C["blue_secondary"], C["blue_main"]])
    im = ax.imshow(P, cmap=cmap, vmin=0)
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.spines[["top", "right"]].set_visible(True)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Pairwise co-visible hours (elevation $>20\\degree$)")
    fmt = "{:.0f}" if P.max() >= 20 else "{:.1f}"
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, fmt.format(P[i, j]), ha="center", va="center",
                        fontsize=8.5,
                        color="white" if P[i, j] > P.max() * 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("co-visible hours per year", color=MUTED, fontsize=10.5)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_edgecolor(MUTED)

    recs = d["handover_records"]
    rates = ["0.25", "0.5", "1.0", "2.0", "5.0"]
    frac = [100 * np.mean([r["profitable"].get(k, False) for r in recs])
            for k in rates]
    x = np.arange(len(rates))
    ax2.bar(x, frac, width=0.62, color=C["blue_secondary"], zorder=3, **EDGE)
    for xi, f in zip(x, frac):
        ax2.text(xi, f + 1.5, f"{f:.0f}%", ha="center", fontsize=10.5, color=INK)
    ax2.axhline(10, color=PALETTE[1], lw=1.4, ls="--", zorder=4)
    ax2.text(-0.4, 14, "feasibility threshold (10%)", ha="left", zorder=6,
             fontsize=10, color=PALETTE[1],
             bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax2.set_xticks(x, rates)
    ax2.set_xlabel("terminal slew rate $\\omega_{max}$  (deg s$^{-1}$)")
    ax2.set_ylabel("passes admitting a\nprofitable handover (%)")
    ax2.set_ylim(0, max(105, max(frac) * 1.2))
    ax2.set_title("Handover profitability")
    save(fig, "fig1_covisibility.pdf")


# ---------------------------------------------------------------------------
# 2. co-visible window and look-angle statistics
# ---------------------------------------------------------------------------

def fig2_windows():
    d = load("e1_covisibility.json")
    if d is None:
        return
    recs = [r for r in d["handover_records"] if r["covis_s"] > 0]
    if not recs:
        return
    covis = np.array([r["covis_s"] for r in recs])
    sep = np.array([r["sep_deg_mean"] for r in recs])
    nsta = np.array([r["n_stations_seen"] for r in d["handover_records"]])

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11.0, 3.3),
                                     gridspec_kw={"wspace": 0.33})
    a1.hist(covis, bins=18, color=C["blue_secondary"], zorder=3, **EDGE)
    a1.axvline(np.median(covis), color=PALETTE[1], lw=1.6, ls="--", zorder=4)
    a1.text(np.median(covis) * 1.05, a1.get_ylim()[1] * 0.88,
            f"median {np.median(covis):.0f} s", fontsize=10, color=PALETTE[1])
    a1.set_xlabel("co-visible window duration (s)")
    a1.set_ylabel("number of network passes")
    a1.set_title("How long two stations overlap")

    a2.hist(sep, bins=18, color=C["green_2"], zorder=3, **EDGE)
    a2.axvline(sep.mean(), color=PALETTE[1], lw=1.6, ls="--", zorder=4)
    a2.text(sep.mean() * 1.03, a2.get_ylim()[1] * 0.88,
            f"mean {sep.mean():.1f}$\\degree$", fontsize=10, color=PALETTE[1])
    a2.set_xlabel("look-angle separation at satellite (deg)")
    a2.set_ylabel("number of network passes")
    a2.set_title("How far the gimbal must travel")

    vals, counts = np.unique(nsta, return_counts=True)
    a3.bar(vals, 100 * counts / counts.sum(), width=0.62,
           color=C["red_2"], zorder=3, **EDGE)
    for v, c in zip(vals, 100 * counts / counts.sum()):
        a3.text(v, c + 1.0, f"{c:.0f}%", ha="center", fontsize=10, color=INK)
    a3.set_xlabel("stations reached during one network pass")
    a3.set_ylabel("share of passes (%)")
    a3.set_xticks(vals)
    a3.set_title("How many stations a pass can serve")
    save(fig, "fig2_windows.pdf")


# ---------------------------------------------------------------------------
# 3. link budget against elevation
# ---------------------------------------------------------------------------

def fig3_linkbudget():
    from src.channel import STUDY_DOWNLINK, Channel, make_site_optics
    from src.qkd import QKDParams, asymptotic_key_rate_bps, qber
    from src.stations import BEHERA_SITES

    p = QKDParams(e_detector=0.00993, dark_count_prob=3.487e-6)
    elev = np.linspace(10.0, 90.0, 200)
    re, h = 6371.0, 500.0
    e = np.radians(elev)
    rng = np.sqrt((re + h) ** 2 - (re * np.cos(e)) ** 2) - re * np.sin(e)

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3),
                             gridspec_kw={"wspace": 0.30})
    for i, st in enumerate(BEHERA_SITES):
        ch = Channel(STUDY_DOWNLINK, make_site_optics(st))
        loss = ch.total_loss_db(elev, rng)
        eta = 10 ** (-np.asarray(loss) / 10.0)
        axes[0].plot(elev, loss, color=PALETTE[i], label=st.short)
        axes[1].plot(elev, 100 * np.asarray(qber(eta, p)), color=PALETTE[i],
                     label=st.short)
        axes[2].semilogy(elev, asymptotic_key_rate_bps(eta, p),
                         color=PALETTE[i], label=st.short)
    for a, lab, t in ((axes[0], "total link loss (dB)", "Loss"),
                      (axes[1], "QBER (%)", "Error rate"),
                      (axes[2], "asymptotic key rate (bit s$^{-1}$)", "Key rate")):
        a.set_xlabel("elevation (deg)")
        a.set_ylabel(lab)
        a.set_title(t)
    axes[0].legend(fontsize=10.5)
    save(fig, "fig3_linkbudget.pdf")


# ---------------------------------------------------------------------------
# 4. the finite-key cliff
# ---------------------------------------------------------------------------

def fig4_cliff():
    d = load("e5_finite_key.json")
    if d is None:
        return
    rows = d["cliff"]
    loss = [r["loss_db"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.8, 3.4),
                                 gridspec_kw={"wspace": 0.30})
    a1.semilogy(loss, [r["asym_bps"] for r in rows], marker=MARKERS[0],
                color=PALETTE[0])
    a1.set_xlabel("total link loss (dB)")
    a1.set_ylabel("asymptotic key rate (bit s$^{-1}$)")
    a1.set_title("Asymptotic rate falls smoothly")

    a2.semilogy(loss, [r["cliff_s"] for r in rows], marker=MARKERS[1],
                color=PALETTE[1])
    a2.axhspan(200, 400, color=C["green_1"], zorder=0)
    a2.text(loss[0] + 0.3, 250, "one LEO pass", fontsize=10, color=C["teal"])
    a2.set_xlabel("total link loss (dB)")
    a2.set_ylabel("pointing time to first\nnon-zero finite key (s)")
    a2.set_title("The composable cliff does not")
    save(fig, "fig4_finite_key_cliff.pdf")


# ---------------------------------------------------------------------------
# 5. cliff sensitivity to the protocol operating point
# ---------------------------------------------------------------------------

def fig5_cliff_sensitivity():
    d = load("e5_finite_key.json")
    if d is None or not d.get("cliff_sensitivity"):
        return
    sens = d["cliff_sensitivity"]
    pzs = sorted({float(k.split("_")[0]) for k in sens})
    pmus = sorted({float(k.split("_")[1]) for k in sens}, reverse=True)
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for i, pm in enumerate(pmus):
        y = [sens.get(f"{pz}_{pm}") for pz in pzs]
        ax.semilogy(pzs, y, marker=MARKERS[i], color=PALETTE[i],
                    label=f"$p_\\mu={pm}$")
    ax.set_xlabel("key-basis probability $p_Z$")
    ax.set_ylabel("finite-key cliff at 25 dB (s)")
    ax.set_title("The cliff is a design choice, not a constant")
    ax.legend(fontsize=10.5)
    save(fig, "fig5_cliff_sensitivity.pdf")


# ---------------------------------------------------------------------------
# 6. one schedule, three ways of accounting for its key
# ---------------------------------------------------------------------------

POL = ["B1_static", "B2_greedy_elev", "B3_greedy_rate", "B4_round_robin",
       "B5_prop_fair", "FK_planner", "B6_reference"]
POL_LABEL = {"B1_static": "B1 static", "B2_greedy_elev": "B2 max elevation",
             "B3_greedy_rate": "B3 max rate", "B4_round_robin": "B4 round robin",
             "B5_prop_fair": "B5 proportional fair",
             "FK_planner": "FK planner (this work)",
             "B6_reference": "B6 reference", "PPO": "PPO"}


def fig6_raw_vs_distilled():
    d = load("e3_baselines.json")
    if d is None:
        return
    res = d["results"]
    keys = [("raw_sifted_total", "raw sifted detections"),
            ("key_asymptotic_bits", "asymptotic key"),
            ("distilled_bits", "composable finite key")]
    x, w = np.arange(len(POL)), 0.26
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    for i, (k, lab) in enumerate(keys):
        v = np.array([res[n][k]["mean"] for n in POL])
        r = v / v[0] * 100
        ax.bar(x + (i - 1) * (w + 0.01), r, w, label=lab, zorder=3,
               color=[C["neutral"], C["red_2"], C["blue_main"]][i], **EDGE)
        for xi, ri in zip(x, r):
            ax.text(xi + (i - 1) * (w + 0.01), ri + 6, f"{ri:.0f}", ha="center",
                    fontsize=8.5, color=INK)
    ax.axhline(100, color=MUTED, lw=0.9, ls=":")
    ax.set_xticks(x, [POL_LABEL[n].replace(" ", "\n", 1) for n in POL], fontsize=10)
    ax.set_ylabel("% of B1 static")
    ax.set_title("The same schedules under three accountings")
    ax.legend(loc="upper left", fontsize=10.5)
    save(fig, "fig6_raw_vs_distilled.pdf")


# ---------------------------------------------------------------------------
# 7. response to slew rate, India and the European control
# ---------------------------------------------------------------------------

def fig7_slew():
    d = load("e4_slew_sweep.json")
    if d is None or "india" not in d["table"]:
        return
    tab = d["table"]
    pols = ["B1_static", "B3_greedy_rate", "B5_prop_fair", "B6_reference",
            "FK_planner"]
    nets = [n for n in ("india", "europe") if n in tab]
    fig, axes = plt.subplots(1, len(nets) + 1, figsize=(4.1 * (len(nets) + 1), 3.5),
                             gridspec_kw={"wspace": 0.30})
    for ax, net in zip(axes, nets):
        om = sorted(float(k) for k in tab[net])
        for i, p in enumerate(pols):
            ax.plot(om, [tab[net][str(o)]["results"][p]["distilled_bits"]["mean"] / 1e5
                         for o in om], marker=MARKERS[i], color=PALETTE[i],
                    label=POL_LABEL[p])
        ax.set_ylabel("distilled key per day ($10^5$ bits)")
        ax.set_title(f"Yield, {'Indian network' if net == 'india' else 'European control'}")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.37, 0.0))
    ax = axes[-1]
    for net, ls in zip(nets, ("-", "--")):
        om = sorted(float(k) for k in tab[net])
        for i, p in ((2, "B5_prop_fair"), (3, "B6_reference"), (4, "FK_planner")):
            ax.plot(om, [tab[net][str(o)]["results"][p]["handovers"]["mean"]
                         for o in om], marker=MARKERS[i], color=PALETTE[i], ls=ls,
                    label=f"{POL_LABEL[p]}, {net.capitalize()}")
    ax.set_ylabel("handovers per day")
    ax.set_title("Switching behaviour")
    ax.legend(ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    from matplotlib.ticker import NullFormatter, NullLocator
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(om, [f"{o:g}" for o in om])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("slew rate $\\omega_{max}$  (deg s$^{-1}$)")
    save(fig, "fig7_slew_sweep.pdf")


# ---------------------------------------------------------------------------
# 8. one pass of scheduling, drawn
# ---------------------------------------------------------------------------

def fig8_timeline():
    """Draw the busiest network pass of the held-out episodes, step by step."""
    from scripts.common import EVAL_SEED0, build_env, setup
    from src.baselines import (Planner, fk_planner, proportional_fair,
                               run_actions, run_policy, static_single)

    env = build_env(setup())
    sc = env.sc
    names, n = sc.geom.station_names, sc.n
    best = (-1, None)
    for seed in range(EVAL_SEED0, EVAL_SEED0 + 40):
        env.reset(seed=seed)
        ends = np.flatnonzero(env.gap_after) + 1
        starts = np.concatenate([[0], ends[:-1]])
        for a, b in zip(starts, ends):
            sc_ = (sc.visible[env.idx[a:b]].sum(axis=1) >= 2).sum() \
                * (env.kappa[a:b].min(axis=0) > 0.5).sum()
            if sc_ > best[0]:
                best = (sc_, (seed, int(a), int(b)))
    seed, lo, hi = best[1]
    env.reset(seed=seed)
    idx = env.idx
    orig = sc.geom.orig_step[idx]
    elev = sc.geom.elevation_deg[idx]
    t0 = orig[lo] * sc.geom.dt_s
    t_s = orig[lo:hi] * sc.geom.dt_s - t0

    traces = {}
    run_policy(env, static_single(0), seed=seed)
    traces["B1 static"] = list(env.trace)
    run_policy(env, proportional_fair(), seed=seed)
    traces["B5 proportional fair"] = list(env.trace)
    run_policy(env, fk_planner(), seed=seed)
    traces["FK planner"] = list(env.trace)
    env.reset(seed=seed)
    _, acts = Planner(env).reference()
    run_actions(env, acts, seed=seed)
    traces["B6 reference"] = list(env.trace)

    fig, axes = plt.subplots(5, 1, figsize=(9.6, 8.6), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1, 1, 1, 1],
                                          "hspace": 0.18})
    for j in range(n):
        vis = sc.visible[idx[lo:hi], j]
        axes[0].plot(t_s, np.where(vis, elev[lo:hi, j], np.nan),
                     color=PALETTE[j % len(PALETTE)], lw=1.8, label=names[j])
    axes[0].set_ylabel("elevation (deg)")
    axes[0].set_title("One network pass and how four schedulers spend it")
    axes[0].legend(ncol=n, fontsize=10, loc="upper center")
    axes[0].set_ylim(sc.cfg.min_elev_deg, 95)

    pos = {int(v): k for k, v in enumerate(idx)}
    for ax, (label, tr) in zip(axes[1:], traces.items()):
        for row, target, slewing in tr:
            k = pos.get(int(row))
            if k is None or not (lo <= k < hi) or target == 0:
                continue
            c = C["neutral"] if slewing else PALETTE[(target - 1) % len(PALETTE)]
            ax.barh(target - 1, sc.geom.dt_s, left=orig[k] * sc.geom.dt_s - t0,
                    height=0.74, color=c, linewidth=0, zorder=3)
        ax.set_yticks(range(n), names, fontsize=10)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_ylabel(label, fontsize=11)
    axes[-1].set_xlabel("time since start of pass (s)")
    axes[1].text(0.995, 0.90, "grey is acquisition or handover dead time",
                 transform=axes[1].transAxes, ha="right", fontsize=10, color=MUTED)
    save(fig, "fig8_timeline.pdf")


# ---------------------------------------------------------------------------
# 8b. block accumulation over a three-day horizon
# ---------------------------------------------------------------------------

def fig12_accumulation(seed=10003):
    from scripts.common import build_env, setup
    from src.baselines import proportional_fair, round_robin, run_policy

    env = build_env(setup(episode_hours=72.0))
    sc = env.sc
    names, cliff = sc.geom.station_names, sc.cliff_sifted
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7),
                             gridspec_kw={"wspace": 0.22}, sharey=True)
    for ax, (label, pol) in zip(axes, (("B4 round robin", round_robin()),
                                       ("B5 proportional fair", proportional_fair()))):
        run_policy(env, pol, seed=seed)
        tr = env.block_trace
        if not tr:
            continue
        t_h = np.array([sc.t_s[int(r)] for r, _, _ in tr]) / 3600.0
        t_h = t_h - env.t0_s / 3600.0
        sift = np.maximum(np.array([x for _, x, _ in tr]), 1.0)
        for j in range(sift.shape[1]):
            ax.step(t_h, sift[:, j], where="post", color=PALETTE[j % len(PALETTE)],
                    lw=2.2, label=names[j])
        ax.axhline(cliff, color=INK, lw=1.4, ls="--", zorder=5)
        ax.set_yscale("log")
        ax.set_ylim(1e4, None)
        ax.set_xlabel("time since start of the accounting horizon (hours)")
        ax.set_title(label)
    axes[0].set_ylabel("sifted detections pooled in the block")
    axes[1].text(0.03, 0.74, "threshold $n^\\ast$", transform=axes[1].transAxes,
                 fontsize=10, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(l), loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig12_accumulation.pdf")


# ---------------------------------------------------------------------------
# 9. learning curves, all seeds
# ---------------------------------------------------------------------------

def _runs(pattern):
    import glob
    out = []
    for p in sorted(glob.glob(os.path.join(TABLES, pattern))):
        with open(p) as fh:
            out.append(json.load(fh))
    return out


def fig9_learning():
    runs = _runs("ppo_india_m1_era5_none_seed*.json")
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    n = min(len(r["learning_curve"]) for r in runs)
    c = np.array([np.array(r["learning_curve"])[:n, 1] for r in runs])
    x = np.array(runs[0]["learning_curve"])[:n, 0] / 1e6
    k = 9
    sm = np.array([np.convolve(row, np.ones(k) / k, mode="valid") for row in c])
    for row in sm:
        ax.plot(x[k - 1:], row, color=C["blue_secondary"], lw=1.0, alpha=0.45)
    ax.plot(x[k - 1:], sm.mean(axis=0), color=PALETTE[0], lw=2.0,
            label=f"mean of {len(runs)} seeds")
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("mean shaped episode return")
    ax.set_title("Training progress")
    ax.legend(fontsize=10.5)
    save(fig, "fig9_learning_curve.pdf")


# ---------------------------------------------------------------------------
# 10. headline comparison
# ---------------------------------------------------------------------------

def fig10_main():
    d, sm = load("e3_baselines.json"), load("summary.json")
    if d is None or sm is None or not sm.get("main"):
        return
    res, g = d["results"], sm["main"]
    ref = res["B6_reference"]["distilled_bits"]["mean"]
    ub = res["UB"]["distilled_bits"]["mean"]
    names = POL[:5] + ["PPO", "FK_planner", "B6_reference"]
    vals = [res[n]["distilled_bits"]["mean"] / ref * 100 if n != "PPO"
            else g["pct_of_reference"]["mean"] for n in names]
    errs = [res[n]["distilled_bits"]["ci95"] / ref * 100 if n != "PPO"
            else g["pct_of_reference"]["ci95"] for n in names]
    jain = [res[n]["jain_of_mean"] if n != "PPO" else g["jain_of_mean"]["mean"]
            for n in names]
    colors = [C["blue_main"] if n == "FK_planner" else
              C["blue_secondary"] if n == "PPO" else
              (C["green_3"] if n == "B6_reference" else C["red_2"]) for n in names]
    y = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.7),
                                 gridspec_kw={"width_ratios": [1.35, 1],
                                              "wspace": 0.08})
    a1.barh(y, vals, xerr=errs, color=colors, height=0.66, zorder=3, **EDGE,
            error_kw=dict(ecolor="black", lw=1.4, capsize=3.5))
    a1.set_yticks(y, [POL_LABEL[n] for n in names], fontsize=10.5)
    a1.invert_yaxis()
    a1.set_xlabel("% of the perfect-information reference B6")
    a1.set_title("Distilled key per day")
    a1.set_xlim(0, 128)
    for yi, v, e in zip(y, vals, errs):
        a1.text(v + e + 1.5, yi, f"{v:.0f}%", va="center", fontsize=10, color=INK)
    a1.text(0.99, 0.97, f"certified bound\nUB = {ub / ref * 100:.0f}% of B6",
            transform=a1.transAxes, ha="right", va="top", fontsize=10, color=MUTED)
    a2.barh(y, jain, color=colors, height=0.66, zorder=3, **EDGE)
    a2.set_yticks(y, [])
    a2.set_xlabel("Jain index of mean key per station")
    a2.set_xlim(0, 1)
    a2.invert_yaxis()
    a2.set_title("Fairness across stations")
    save(fig, "fig10_main_results.pdf")


# ---------------------------------------------------------------------------
# 11. where the key goes
# ---------------------------------------------------------------------------

def fig11_per_station():
    d, sm = load("e3_baselines.json"), load("summary.json")
    if d is None or sm is None or not sm.get("main"):
        return
    res = d["results"]
    names = ["Hanle", "Nainital", "Dehradun", "MtAbu", "Bengaluru", "Shillong"]
    pols = POL[:5] + ["PPO", "FK_planner", "B6_reference"]
    mat = np.array([res[p]["per_station_bits_mean"] if p != "PPO"
                    else sm["main"]["per_station_bits_mean"] for p in pols])
    frac = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0) * 100
    fig, ax = plt.subplots(figsize=(9.0, 3.7))
    left = np.zeros(len(pols))
    for j, nm in enumerate(names):
        ax.barh(np.arange(len(pols)), frac[:, j], left=left, height=0.64,
                color=PALETTE[j % len(PALETTE)], label=nm, zorder=3,
                **EDGE)
        for i in range(len(pols)):
            if frac[i, j] > 7:
                ax.text(left[i] + frac[i, j] / 2, i, f"{frac[i, j]:.0f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if j < 5 else "black")
        left += frac[:, j]
    ax.set_yticks(range(len(pols)), [POL_LABEL[p] for p in pols], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlabel("share of distilled key (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Which stations receive key")
    ax.legend(ncol=len(names), fontsize=10, loc="lower center",
              bbox_to_anchor=(0.5, -0.32))
    save(fig, "fig11_per_station.pdf")


# ---------------------------------------------------------------------------
# 14. exact optimum on small instances; 15. scaling with network size
# ---------------------------------------------------------------------------

def fig14_exact():
    d = load("e9_exact.json")
    if d is None:
        return
    tab = d["table"]
    order = [k for k in ("n2_dt20", "n2_dt10", "n2_dt20_slew0.5", "n2_dt20_jul",
                         "n3_dt30", "n3_dt20", "n3_dt30_slew0.5") if k in tab]
    lab = {"n2_dt20": "2 stations\n20 s", "n2_dt10": "2 stations\n10 s",
           "n2_dt20_slew0.5": "2 stations\n20 s, 0.5°/s",
           "n2_dt20_jul": "2 stations\n20 s, July",
           "n3_dt30": "3 stations\n30 s", "n3_dt20": "3 stations\n20 s",
           "n3_dt30_slew0.5": "3 stations\n30 s, 0.5°/s"}
    series = [("B5_prop_fair_over_opt", "B5 proportional fair", C["red_2"]),
              ("FK_planner_over_opt", "FK planner (causal)", C["blue_main"]),
              ("B6_over_opt", "B6 reference", C["green_3"])]
    x, w = np.arange(len(order)), 0.26
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    for i, (k, l, c) in enumerate(series):
        v = [tab[o]["summary"][k] * 100 for o in order]
        ax.bar(x + (i - 1) * (w + 0.01), v, w, color=c, label=l, zorder=3, **EDGE)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1) * (w + 0.01), vi + 1.2, f"{vi:.0f}" if vi < 99.5
                    else f"{vi:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(100, color=MUTED, lw=0.9, ls=":")
    ax.set_xticks(x, [lab[o] for o in order], fontsize=9.5)
    ax.set_ylabel("% of the exact optimum")
    ax.set_ylim(0, 118)
    ax.set_title("Schedulers against the exact perfect-information optimum")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    save(fig, "fig14_exact.pdf")


def fig15_scaling():
    d = load("e10_scaling.json")
    if d is None:
        return
    tab = d["table"]
    nets = sorted(tab, key=lambda k: tab[k]["n_stations"])
    n = [tab[k]["n_stations"] for k in nets]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6),
                                 gridspec_kw={"wspace": 0.30})
    for i, (p, l) in enumerate((("B1_static", "B1 static"),
                                ("B5_prop_fair", "B5 proportional fair"),
                                ("B6_reference", "B6 reference"),
                                ("FK_planner", "FK planner (this work)"))):
        col = PALETTE[[0, 2, 3, 4][i]] if p != "FK_planner" else C["blue_main"]
        col = {"B1_static": PALETTE[4], "B5_prop_fair": C["red_strong"],
               "B6_reference": C["green_3"], "FK_planner": C["blue_main"]}[p]
        a1.plot(n, [tab[k]["results"][p]["distilled_bits"]["mean"] / 1e6
                    for k in nets], marker=MARKERS[i], color=col, label=l)
    a1.set_xlabel("ground stations in the network")
    a1.set_ylabel("distilled key per day ($10^6$ bits)")
    a1.set_title("Yield against network size")
    a1.legend(fontsize=10)
    a2.plot(n, [tab[k]["decision_cost"]["ms_per_replan_mean"] for k in nets],
            marker="o", color=C["blue_main"], label="mean")
    a2.plot(n, [tab[k]["decision_cost"]["ms_per_replan_max"] for k in nets],
            marker="s", color=C["red_strong"], ls="--", label="worst case")
    a2.set_xlabel("ground stations in the network")
    a2.set_ylabel("time per re-plan (ms)")
    a2.set_title("Cost of one plan of the FK planner")
    a2.legend(fontsize=10)
    save(fig, "fig15_scaling.pdf")


# ---------------------------------------------------------------------------
# 13. every training seed, full model and ablations
# ---------------------------------------------------------------------------

def fig13_seeds():
    d, sm = load("e3_baselines.json"), load("summary.json")
    if d is None or sm is None or not sm.get("main"):
        return
    res = d["results"]
    ref = res["B6_reference"]["distilled_bits"]["mean"]
    rows = [("main", "Full model"), ("ablate_no_block", "No block state"),
            ("ablate_no_forecast", "No forecast"),
            ("ablate_no_shaping", "No shaping"), ("ablate_myopic", "Myopic"),
            ("synthetic_trained", "Trained on synthetic cloud")]
    rows = [(k, lab) for k, lab in rows if sm.get(k)]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    for i, (k, lab) in enumerate(rows):
        v = np.array(sm[k]["pct_of_reference_per_seed"])
        ax.scatter(v, np.full(len(v), i), s=70, zorder=3, alpha=0.85,
                   color=C["blue_main"] if i == 0 else C["red_2"],
                   edgecolors="black", linewidths=1.0)
        ax.plot([v.mean()] * 2, [i - 0.32, i + 0.32], color=INK, lw=2.6, zorder=4)
    b5 = res["B5_prop_fair"]["distilled_bits"]["mean"] / ref * 100
    ax.axvline(b5, color=PALETTE[1], lw=1.4, ls="--")
    ax.text(b5 + 1.0, len(rows) - 2, "B5 proportional fair", fontsize=10,
            color=PALETTE[1])
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlabel("% of the perfect-information reference B6, one dot per training seed")
    ax.set_title("Seed-to-seed spread")
    save(fig, "fig13_seeds.pdf")


def main():
    os.makedirs(FIGS, exist_ok=True)
    style()
    for fn in (fig0_concept, fig0b_mechanism, fig1_covisibility, fig2_windows, fig3_linkbudget, fig4_cliff,
               fig5_cliff_sensitivity, fig6_raw_vs_distilled, fig7_slew,
               fig8_timeline, fig12_accumulation, fig9_learning, fig10_main,
               fig11_per_station, fig13_seeds, fig14_exact, fig15_scaling):
        try:
            fn()
        except Exception as exc:                               # pragma: no cover
            print(f"  skip {fn.__name__} ({type(exc).__name__}: {exc})")
    print(f"\nfigures in {FIGS}")


if __name__ == "__main__":
    main()
