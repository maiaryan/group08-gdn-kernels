"""Build the report figures (PNG) from measured results. No GPU needed.

    python scripts/make_figures.py --results results/tesla_t4

  fig_latency.png         median latency vs batch size (log scale), p25-p75 bars, one line per key method
  fig_pct_peak.png        achieved bandwidth as % of the GPU's peak vs batch size (why: the kernel is memory-bound)
  fig_agent_progress.png  best score so far vs candidate number, for every agent run and random-search run
                          (same budget, same scorer): the equal-budget comparison in one picture
"""

import argparse
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")  # no screen needed (Colab / Kaggle / servers)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import CONTEST, autotune_labels, load  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def key_methods(d):
    labs = autotune_labels(d)
    ms = [("torch_batched", "PyTorch (batched)"), ("fla_triton", "FLA (Triton)"), ("human_v0_naive", "human v0"),
          ("human_v1_warp", "human v1"), ("human_v2_tuned", "human v2 default")]
    if labs:
        ms.append((labs["grid"], "autotune grid best"))
    for mode in ("seeded", "full"):
        runs = [k for k, s in d["agents"].items() if s["mode"] == mode and k in d["T"]]
        if runs:  # the best final run of each mode, so the plot stays readable
            from make_tables import speedup, wls_where

            cw = wls_where(d, lambda b, s, v: s in CONTEST)
            best = max(runs, key=lambda k: speedup(d, k, cw) or 0)
            ms.append((best, f"AI {mode} (best run: {best})"))
    ms.append(("copy_bound", "state copy only"))
    return [(m, lab) for m, lab in ms if m in d["T"]]


def per_size(d, m, field):
    """{batch size: (median of field, median p25, median p75)} over contest + extra default workloads."""
    by = {}
    for r in d["rows"]:
        if r["method"] == m and r["status"] == "ok" and r.get(field) is not None and r["split"] in CONTEST | {"extra"}:
            by.setdefault(r["batch_size"], []).append(r)
    out = {}
    for b, rs in sorted(by.items()):
        out[b] = (statistics.median(r[field] for r in rs),
                  statistics.median(r["p25_us"] for r in rs) if field == "median_us" else None,
                  statistics.median(r["p75_us"] for r in rs) if field == "median_us" else None)
    return out


def fig_lines(d, field, ylabel, title, path, logy):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    for m, lab in key_methods(d):
        ps = per_size(d, m, field)
        if not ps:
            continue
        bs = list(ps)
        ys = [ps[b][0] for b in bs]
        style = dict(marker="o", ms=3, lw=1.4, label=lab)
        if m == "copy_bound":
            style.update(ls="--", color="gray")
        if field == "median_us":
            lo = [ps[b][0] - ps[b][1] for b in bs]
            hi = [ps[b][2] - ps[b][0] for b in bs]
            ax.errorbar(bs, ys, yerr=[lo, hi], capsize=2, **style)
        else:
            ax.plot(bs, ys, **style)
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("batch size B (log scale)")
    ax.set_ylabel(ylabel)
    env = d["env"]
    ax.set_title(f"{title}: {env.get('gpu', '')} ({env.get('platform', '')})", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {os.path.relpath(path, REPO)}")


def fig_progress(d, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    for k, s in sorted(d["agents"].items()):
        p = s.get("progress_best_score") or []
        ax.plot(range(len(p)), p, marker=".", lw=1.4,
                ls="-" if s["mode"] == "seeded" else "-.", label=f"AI agent {k}")
    at = d["autotune"]
    if at:
        for seed, r in sorted(at["random"].items()):
            p = r.get("progress_best_score") or []
            ax.plot(range(1, len(p) + 1), p, lw=1.0, ls=":", color="gray", alpha=0.8,
                    label="autotune random search" if seed == sorted(at["random"])[0] else None)
        ax.axhline(at["grid"]["score"], color="black", lw=0.8, ls="--", label="autotune grid best (40 configs)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("candidate number (0 = the agent's seed program)")
    ax.set_ylabel("best combined_score so far (speedup vs PyTorch)")
    ax.set_title("Search progress at equal budget (search-time scores)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {os.path.relpath(path, REPO)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(REPO, "results", "tesla_t4"))
    args = ap.parse_args()
    d = load(args.results)
    fig_lines(d, "median_us", "median latency (µs, log scale)", "Latency", os.path.join(args.results, "fig_latency.png"), True)
    fig_lines(d, "pct_peak", "% of peak memory bandwidth", "Achieved bandwidth",
              os.path.join(args.results, "fig_pct_peak.png"), False)
    fig_progress(d, os.path.join(args.results, "fig_agent_progress.png"))


if __name__ == "__main__":
    main()
