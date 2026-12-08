#!/usr/bin/env python3
"""Publication figure for the water-concentration sweep.

Reads sweep_water.csv (written by sweep_water.py) and renders a stacked
two-panel figure: product concentrations above, directionality below,
sharing one wide [water] axis.
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, GREEN, NAVY, GREY, FAINT = "#CC1111", "#0B8A3D", "#16223F", "#4A4A4A", "#9AA0A8"
CAT_TOTAL_mM = 5.0            # total catalyst, for the equivalents markers
BARRIER_SET = "A"             # which set to plot; "B" gives the same curves

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.9,
})

rows = [r for r in csv.DictReader(open("sweep_water.csv"))
        if r["barrier_set"].startswith(BARRIER_SET)]
rows.sort(key=lambda r: float(r["water_M"]))

w = [float(r["water_M"]) * 1e3 for r in rows]
c1 = [float(r["conc_1m_mM"]) for r in rows]
c4 = [float(r["conc_4m_mM"]) for r in rows]
dr = [float(r["directionality_pct"]) for r in rows]

MARK = dict(marker="o", ms=3.2, markerfacecolor="white", markeredgewidth=1.0)

fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)


def frame(ax, panel, ylabel, bottom=False, label_equiv=False):
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xlim(4, 51)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3, labelsize=8.5)
    ax.text(-0.012, 1.03, panel, transform=ax.transAxes, fontsize=11,
            fontweight="bold", ha="right", va="bottom")
    lo, top = ax.get_ylim()
    span = top - lo
    for n in (1, 2):
        x = n * CAT_TOTAL_mM
        ax.axvline(x, color=FAINT, lw=0.7, ls=(0, (3, 3)), zorder=1)
        if label_equiv:
            ax.text(x + 0.45, top - 0.03 * span, f"{n} equiv", rotation=90,
                    fontsize=7.5, color=GREY, ha="left", va="top")
    if bottom:
        ax.set_xlabel("[water] / mM", fontsize=9.5)


# ---- panel (a): product concentrations -------------------------------------
ax = axes[0]
ax.plot(w, c1, color=RED, lw=1.8, label="1m", zorder=4, **MARK)
ax.plot(w, c4, color=GREEN, lw=1.8, label="4m", zorder=4, **MARK)
ax.set_ylim(1.4, 3.65)
frame(ax, "(a)", "concentration / mM")
ax.legend(frameon=False, fontsize=9, loc="center right")

# ---- panel (b): directionality ---------------------------------------------
ax = axes[1]
ax.plot(w, dr, color=NAVY, lw=1.8, zorder=4, **MARK)
ax.set_ylim(10, 38)
frame(ax, "(b)", "directionality / %", bottom=True, label_equiv=True)

fig.tight_layout()
fig.subplots_adjust(hspace=0.20)
fig.savefig("water_sweep.png", dpi=600, facecolor="white", bbox_inches="tight")
fig.savefig("water_sweep.pdf", facecolor="white", bbox_inches="tight")
print("wrote water_sweep.png and water_sweep.pdf")
