"""Draw the report's §3 figure: the agent search loop and the autotuner sharing one evaluator.

    python scripts/make_loop_figure.py      ->  results/fig_agent_loop.png
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="#333", lw=1))
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=8.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.24, body, ha="center", va="top", fontsize=7, linespacing=1.35)


def arrow(ax, a, b, text="", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#333",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.06, text, ha="center", fontsize=6.8, style="italic")


fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=200)
ax.set_xlim(0, 8.2)
ax.set_ylim(0, 4.0)
ax.axis("off")

box(ax, 0.1, 2.55, 1.9, 1.3, "Seed program", "full: naive v0\nseeded: human v2\n(CUDA_SRC +\nlaunch_config)", "#e8eef7")
box(ax, 2.35, 2.55, 2.1, 1.3, "OpenEvolve 0.4.1", "program database\n(2 islands, pop. 40)\npicks a parent; prompt =\ntask + code + past scores\n+ evaluator feedback", "#e8eef7")
box(ax, 4.8, 2.55, 1.6, 1.3, "Gemini 3.5\nFlash-Lite", "\nreturns a\nSEARCH/REPLACE\nedit (1 call =\n1 iteration)", "#fdf0e0")
box(ax, 2.35, 0.15, 4.05, 1.85, "Shared evaluator (own process per candidate)",
    "1. static check of the Python part\n2. NVRTC compile for sm_75\n"
    "3. correctness: B = 3, 8, 16, 32, gate open,\n    + repeat launch into fresh buffers (atol = rtol = 0.01)\n"
    "4. time vs PyTorch: 2 x 20 calls, cold L2, B = 8, 16, 32\n"
    "-> combined_score (geo-mean speedup; 0 if wrong)", "#eaf5ea")
box(ax, 6.75, 0.15, 1.35, 1.85, "Autotuner\n(non-ML)", "\nhuman v2 configs\nWARPS x ROWS\nx STREAMING\nrandom: 20\ngrid: 40", "#f2f2f2")

arrow(ax, (2.0, 3.2), (2.35, 3.2))
arrow(ax, (4.45, 3.2), (4.8, 3.2), "prompt")
arrow(ax, (5.6, 2.55), (5.0, 2.0), "candidate")
arrow(ax, (2.9, 2.0), (3.1, 2.55), rad=-0.2)
ax.text(2.05, 2.25, "score + errors,\nlatency, % peak", ha="center", fontsize=6.8, style="italic")
arrow(ax, (6.75, 1.05), (6.4, 1.05))
ax.text(4.1, 3.93, "20 iterations per run x 3 seeds per mode; same scorer and budget for agent and autotuner",
        ha="center", fontsize=7.5)
fig.tight_layout()
out = os.path.join(REPO, "results", "fig_agent_loop.png")
fig.savefig(out)
print(f"Wrote {os.path.relpath(out, REPO)}")
