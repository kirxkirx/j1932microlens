#!/usr/bin/env python3
"""Plot baseline G and |b| for the deduplicated Gaia DR3 and DR4 samples."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent           # gaia_microlensing_catalogs/
POINT_COLOR = "#354f67"
STAR_FACE, STAR_EDGE = "#af421e", "#842d12"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=HERE.parent / "figures")
    parser.add_argument("--research-dir", type=Path, default=HERE)
    args = parser.parse_args()

    report = json.loads((args.research_dir / "gaia_union_comparison.json").read_text())
    with (args.research_dir / "union_events.csv").open(newline="") as table:
        events = list(csv.DictReader(table))
    counts = Counter(row["membership"] for row in events)
    assert len(events) == 1477 and counts == {"DR3+DR4": 246, "DR3 only": 117, "DR4 only": 1114}
    assert len({row["dr3_source_id"] for row in events if row["dr3_source_id"]}) == 363
    assert len({row["dr4_source_id"] for row in events if row["dr4_source_id"]}) == 1360

    target = report["j1932"]
    j1932_b, j1932_g = target["abs_b_deg"], target["DR4"]["phot_g_mean_mag"]
    points = [(abs(float(row["b"])), float(row["baseline_G"]), row["membership"]) for row in events]
    assert sum(g < j1932_g for _, g, _ in points) == 49
    assert sum(b >= j1932_b for b, _, _ in points) == 12
    assert sum(b >= j1932_b and g < j1932_g for b, g, _ in points) == 0

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.4, 3.05))
    dr4_b, dr4_g = zip(*[(b, g) for b, g, membership in points if membership != "DR3 only"])
    dr3_b, dr3_g = zip(*[(b, g) for b, g, membership in points if membership == "DR3 only"])
    ax.scatter(dr4_b, dr4_g, s=13, color=POINT_COLOR, alpha=0.73, edgecolors="none",
               zorder=2, label="Gaia DR4")
    ax.scatter(dr3_b, dr3_g, s=17, facecolors="none", edgecolors=POINT_COLOR,
               linewidths=0.7, zorder=2.1, label="Gaia DR3 only")
    ax.axhline(j1932_g, color="0.55", ls="--", lw=0.9, zorder=1)
    ax.axvline(j1932_b, color="0.55", ls="--", lw=0.9, zorder=1)
    ax.scatter([j1932_b], [j1932_g], marker="*", s=100, color=STAR_FACE,
               edgecolors=STAR_EDGE, linewidths=0.6, zorder=3)
    ax.text(j1932_b - 0.75, j1932_g - 0.22, "J1932", color=STAR_EDGE,
            ha="right", va="bottom", fontsize=10.5)
    ax.legend(loc="upper right", frameon=False, labelcolor=POINT_COLOR,
              fontsize=9, handletextpad=0.45, borderaxespad=0.6)
    xmin, xmax, ymin, ymax = -0.6, 38.0, 13.0, 21.5
    assert all(xmin < b < xmax and ymin < g < ymax for b, g, _ in points)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.set_xlabel(r"Distance from the Galactic plane $|b|$ (deg)")
    ax.set_ylabel(r"Baseline $G$ (mag)")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.grid(False)
    fig.subplots_adjust(left=0.108, right=0.980, bottom=0.144, top=0.970)

    args.outdir.mkdir(parents=True, exist_ok=True)
    output = args.outdir / "Gaia_comparison.pdf"
    fig.savefig(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
