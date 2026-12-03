"""Graphical abstract: a three-column bump chart of the eight pixel-level models, in-region,
out-of-region under each pipeline's native handling of the missing cloudy month, and out-of-region
under the consistent training-median fill.

Every number is read through sources.load() (table1_filled.csv and rank_correlations.csv), so the
figure cannot drift from Table 1. Writes figures/graphical_abstract.{pdf,png}; both are listed in
make_figures.py's manifest as generated files and hashed in figures/manifest.lock.
PDF metadata carries no creation date so that the output is byte-reproducible.

Run: python scripts/make_graphical_abstract.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(PAPER, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "writeup", "figures"))
import sources as S  # noqa: E402
from figstyle import OKABE, apply_style  # noqa: E402

# prediction-file key -> (label, colour group); the eight pixel-level models of the CEA abstract
SHOW = [("ltae", "L-TAE", "dense"), ("transformer", "Transformer", "dense"), ("ltae_s", "L-TAE-S", "gate"),
        ("tempcnn", "TempCNN", "dense"), ("timesnet", "TimesNet", "dense"), ("tabnet", "TabNet", "tabnet"),
        ("cnn_bilstm", "CNN-BiLSTM", "dense"), ("base_lr", "Logistic Reg.", "linear")]
COLOR = {"dense": OKABE["vermillion"], "gate": OKABE["skyblue"], "tabnet": OKABE["blue"], "linear": OKABE["orange"]}
COLS = ["in_region_f1m", "oor_pub_f1m", "oor_filled_f1m"]
HEAD = [("IN-REGION", "field-wise validation"),
        ("OUT-OF-REGION", "native handling of the\nmissing cloudy month"),
        ("OUT-OF-REGION", "consistent fill of the\nmissing cloudy month")]


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    r = [0] * len(vals)
    for pos, i in enumerate(order):
        r[i] = pos + 1
    return r


def bezier(ax, x0, y0, x1, y1, color, lw, alpha, z):
    xm = (x0 + x1) / 2
    verts = [(x0, y0), (xm, y0), (xm, y1), (x1, y1)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=color, lw=lw, alpha=alpha, zorder=z, capstyle="round"))


def main():
    t1 = S.load("table1").set_index("key")
    rc = S.load("rank_corr")
    rc = rc[(rc["n"] == 27) & (rc["x"] == "in_region_f1m")].set_index("y")["spearman"]
    sept = S.load("missing_month")
    sept = sept[(sept["region"] == "holdout tile") & (sept["month"] == "September") & (sept["band"] == "B2")]
    sept_pct = float(sept["pct_pixels_missing"].iloc[0])
    sp_native, sp_filled = rc["oor_pub_f1m"], rc["oor_filled_f1m"]

    vals = [[float(t1.loc[k, c]) for k, _, _ in SHOW] for c in COLS]
    rk = [ranks(v) for v in vals]
    n = len(SHOW)

    apply_style()
    fig, ax = plt.subplots(figsize=(10.4, 7.4))
    xs = [0.0, 1.0, 2.0]
    for i, (k, lab, grp) in enumerate(SHOW):
        c = COLOR[grp]
        for j in range(2):
            bezier(ax, xs[j], rk[j][i], xs[j + 1], rk[j + 1][i], c, lw=9, alpha=0.14, z=1)
            bezier(ax, xs[j], rk[j][i], xs[j + 1], rk[j + 1][i], c, lw=2.8, alpha=0.95, z=2)
        for j in range(3):
            ax.scatter(xs[j], rk[j][i], s=120, color=c, edgecolor="white", linewidth=1.5, zorder=4)
            ax.text(xs[j] + 0.045, rk[j][i] - 0.27, f"{vals[j][i]:.2f}", ha="left", va="center", fontsize=8.5, color="#555")
        ax.text(xs[0] - 0.06, rk[0][i], lab, ha="right", va="center", fontsize=12, color="#222")
        ax.text(xs[2] + 0.06, rk[2][i], lab, ha="left", va="center", fontsize=12, color="#222")

    for x, (h, sub) in zip(xs, HEAD):
        ax.text(x, -0.75, h, ha="center", va="bottom", fontsize=13, fontweight="bold", color="#333")
        ax.text(x, -0.62, sub, ha="center", va="top", fontsize=9.5, style="italic", color="#777", linespacing=1.15)
    for r in range(1, n + 1):
        ax.text(xs[0] - 0.95, r, f"#{r}", ha="right", va="center", fontsize=9.5, color="#888")
    ax.text(1.0, n + 0.55, "node value = out-of-region macro-F1 (column 1: in-region)", ha="center", va="center",
            fontsize=9, style="italic", color="#999")
    for x, sp in zip(xs[1:], (sp_native, sp_filled)):
        ax.text(x, n + 0.95, f"Spearman with in-region\n(all 27 models): {sp:.2f}", ha="center",
                va="center", fontsize=9.5, color="#333", linespacing=1.15)

    panel = FancyBboxPatch((-1.02, n + 1.55), 4.04, 2.35, boxstyle="round,pad=0.0,rounding_size=0.10",
                           mutation_aspect=0.25, transform=ax.transData, zorder=0,
                           facecolor="#f2f2f2", edgecolor="#d9d9d9", linewidth=1.0)
    ax.add_patch(panel)
    ax.text(1.0, n + 1.95, "A missing month can masquerade as transfer failure", ha="center", va="center",
            fontsize=14.5, fontweight="bold", color="#1a1a1a")
    ax.text(1.0, n + 2.52,
            f"Cloud removed one month for {sept_pct:.0f}% of holdout pixels (here September, spring in the Southern Hemisphere).\n"
            "Handled per pipeline, the gap reorders the ranking; filled consistently, dense networks lead as in-region.",
            ha="center", va="center", fontsize=10.5, color="#555", linespacing=1.3)
    handles = [Line2D([0], [0], color=COLOR["dense"], lw=3.2, label="Dense temporal network"),
               Line2D([0], [0], color=COLOR["gate"], lw=3.2, label="Sparse-gated L-TAE"),
               Line2D([0], [0], color=COLOR["tabnet"], lw=3.2, label="TabNet"),
               Line2D([0], [0], color=COLOR["linear"], lw=3.2, label="Logistic regression")]
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(1.0, n + 3.35), bbox_transform=ax.transData, ncol=4,
              frameon=False, fontsize=10, handlelength=1.6, columnspacing=1.6)

    ax.set_xlim(-1.35, 3.35)
    ax.set_ylim(n + 4.0, -1.15)
    ax.axis("off")
    fig.tight_layout()
    meta = {"CreationDate": None, "ModDate": None}
    out = os.path.join(PAPER, "figures", "graphical_abstract")
    fig.savefig(out + ".pdf", bbox_inches="tight", metadata=meta)
    fig.savefig(out + ".png", dpi=600, bbox_inches="tight", metadata={"Software": None})
    print(f"wrote {out}.pdf and .png; Spearman native {sp_native:.2f}, filled {sp_filled:.2f}; September {sept_pct:.1f}%")


if __name__ == "__main__":
    main()
