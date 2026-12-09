"""Fig. rankscatter: in-region rank against holdout rank for the 27 models, under the training-median
fill (a) and under each pipeline's native fill as published (b). The paper's central figure (scope D-026).

Reads only allowlisted sources through sources.py: table1 (in-region, filled and published holdout
macro-F1, family, level, features) and rank_corr (Spearman, printed in each panel).
Writes figures/rank_scatter.pdf; make_figures.py hashes it into figures/manifest.lock.
Run: python scripts/make_rank_scatter.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sources as S  # noqa: E402

OUT = os.path.join(S.PAPER, "figures", "rank_scatter.pdf")
NON_DENSE = {"tree ensemble", "linear", "attentive tabular", "classical ensemble"}
# fixed categorical order (validated: CVD dE >= 12.6 deutan; contrast relief via shape + legend + labels)
GROUPS = [("dense pixel temporal network", "#257de0", "o"),
          ("tree, linear, TabNet or classical ensemble", "#f47230", "s"),
          ("other (field-level deep, patch CNN, MiniRocket)", "#00b894", "^")]
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"


def group(r):
    if r["family"] == "deep temporal" and r["level"] == "pixel":
        return 0
    if r["family"] in NON_DENSE:
        return 1
    return 2


def main():
    t = S.load("table1").copy()
    rc = S.load("rank_corr")
    rc = rc[(rc["models"] == "all 27") & (rc["x"] == "in_region_f1m")].set_index("y")["spearman"]
    t["r_in"] = t["in_region_f1m"].rank(ascending=False, method="min")
    t["g"] = t.apply(group, axis=1)
    top3 = t.nsmallest(3, "r_in").index
    panels = [("oor_filled_f1m", "(a) Training-median fill, every pipeline", rc["oor_filled_f1m"]),
              ("oor_pub_f1m", "(b) Each pipeline's native fill (published)", rc["oor_pub_f1m"])]
    n = len(t)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharex=True, sharey=True)
    for ax, (col, title, rho) in zip(axes, panels):
        r_out = t[col].rank(ascending=False, method="min")
        ax.plot([1, n], [1, n], color=GRID, lw=1.2, zorder=0)
        for gi, (lab, colr, mk) in enumerate(GROUPS):
            m = t["g"] == gi
            for feat, face in [("raw", colr), ("xr_fresh", "white")]:
                mm = m & (t["features"] == feat)
                ax.scatter(t.loc[mm, "r_in"], r_out[mm], s=34, marker=mk, facecolor=face, edgecolor=colr,
                           linewidth=1.3, zorder=3)
        for i in top3:
            ax.annotate(t.loc[i, "short"], (t.loc[i, "r_in"], r_out[i]), xytext=(5, -2), textcoords="offset points",
                        fontsize=7, color=INK)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.text(0.97, 0.04, f"Spearman {rho:.2f}", transform=ax.transAxes, ha="right", fontsize=7.5, color=MUTED)
        ax.set_xlim(n + 1, 0)
        ax.set_ylim(n + 1, 0)
        ax.set_xlabel("In-region rank (1 = best)", fontsize=8, color=INK)
        ax.tick_params(labelsize=7, colors=MUTED, length=2)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        ax.set_yticks([1, 5, 10, 15, 20, 25])
    axes[0].set_ylabel("Holdout rank (1 = best)", fontsize=8, color=INK)
    handles = [Line2D([], [], marker=mk, ls="", mfc=c, mec=c, ms=6, label=lab) for lab, c, mk in GROUPS]
    handles += [Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, ms=6, label="raw monthly sequence"),
                Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=6, label="xr_fresh features")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
