"""Plot the existing Q1 injection measurements in native and depth-relative magnitudes."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from control_time import recovery

folder = Path(__file__).resolve().parent
with (folder / "injection_recovery.csv").open() as stream:
    rows = list(csv.DictReader(stream))
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.28), sharey=True, layout="constrained")
styles = [("Boo-02, 1000 per bin", "Boo-02", "boo", 15.5, "#2465a6", "o"),
          ("Vul-01, 100 per bin", "Vul-01", "vul", 14.3, "#a34c1a", "s")]
for run, label, field, limit, color, marker in styles:
    data = [r for r in rows if r["run"] == run]
    mag = np.array([float(r["input_mag"]) for r in data])
    fraction = np.array([float(r["recovery_fraction"]) for r in data])
    low = np.array([float(r["wilson_95_low"]) for r in data])
    high = np.array([float(r["wilson_95_high"]) for r in data])
    grid = np.linspace(mag.min(), mag.max(), 300)
    for axis, offset in zip(axes, [0, limit]):
        axis.errorbar(mag-offset, fraction, yerr=[fraction-low, high-fraction],
                      fmt=marker, ms=3.3, lw=0.7, capsize=1.4, color=color, label=label)
        axis.plot(grid-offset, recovery(grid, limit, field, False), lw=1, color=color)
for axis in axes:
    axis.grid(False)
    axis.tick_params(labelsize=8, direction="in", top=True, right=True)
    axis.set_ylim(-0.04, 1.07)
axes[0].set_ylabel("Fraction recovered", fontsize=9)
axes[0].set_xlabel("Injected unfiltered magnitude", fontsize=9)
axes[1].set_xlabel("Injected mag. minus logged pair limit", fontsize=9)
axes[0].legend(loc="lower left", frameon=False, fontsize=8)
fig.savefig(folder / "injection_curves.pdf", bbox_inches="tight")
