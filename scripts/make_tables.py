"""Build report Tables 3-6 (Markdown) from measured results. No GPU needed.

    python scripts/make_tables.py --results results/tesla_t4

Reads results/<tag>/latency.csv (from run_all.py), env.json, autotune_best.json, agent/*.json and, if present,
correctness.csv and other GPUs' results/*/latency.csv. Writes results/<tag>/tables.md.

Every number here comes from those files. If something is missing, the table says so instead of guessing.

Definitions used below
  speedup         T(torch_batched) / T(method) on the same workload; averaged with the geometric mean
  contest         all contest workloads (the 3 tuning workloads + the held-out ones)
  best non-ML     per workload, the fastest of our human kernels, the autotuned v2 configs and FLA
  win rate        share of contest workloads where the method's median is below the best OTHER non-ML method
  break-even N*   search wall clock / time saved per kernel call: how many calls until the search pays off
"""

import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "torch_batched"
NON_ML_GROUPS = {"human", "autotune", "library"}
CONTEST = {"tune", "contest"}


# ------------------------------------------------------------------ loading

def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load(out_dir: str) -> dict:
    """Everything the tables and figures need, in one dict."""
    with open(os.path.join(out_dir, "latency.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["batch_size"] = int(r["batch_size"]) if r.get("batch_size") else None
        for k in ("median_us", "p25_us", "p75_us", "pct_peak", "gbs", "n"):
            r[k] = _f(r.get(k))
    # Group of methods that could not even be built (their row has no group), e.g. FlashInfer on a T4
    known = {"torch_reference": "default", "torch_batched": "default", "fla_triton": "library",
             "flashinfer": "library", "copy_bound": "bound"}
    methods, group, status_note = [], {}, {}
    for r in rows:
        if r["method"] not in group:
            methods.append(r["method"])
            group[r["method"]] = r.get("group") or known.get(r["method"], "")
        if r["status"] in ("unavailable", "error") and not r.get("workload"):
            status_note[r["method"]] = f"{r['status']}: {r.get('error', '')}"
    T, P, ok_rows, wl = {}, {}, {}, {}
    for r in rows:
        if not r.get("workload"):
            continue
        wl[r["workload"]] = (r["batch_size"], r["split"], r["variant"])
        if r["status"] == "ok" and r["median_us"]:
            T.setdefault(r["method"], {})[r["workload"]] = r["median_us"]
            P.setdefault(r["method"], {})[r["workload"]] = r["pct_peak"]
            ok_rows.setdefault(r["method"], []).append(r)

    def j(name):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
        return None

    env = j("env.json") or {}
    at_path = os.path.join(REPO, env["autotune_json"]) if env.get("autotune_json") else os.path.join(out_dir, "autotune_best.json")
    autotune = None
    if os.path.exists(at_path):
        with open(at_path) as f:
            autotune = json.load(f)
    agent_dir = os.path.join(out_dir, "agent")
    if not glob.glob(os.path.join(agent_dir, "*.json")):
        agent_dir = os.path.join(REPO, "results", "tesla_t4", "agent")  # where the searches ran
    agents = {}
    for p in sorted(glob.glob(os.path.join(agent_dir, "*.json"))):
        with open(p) as f:
            s = json.load(f)
        agents[f"{s['mode']}_seed{s['seed']}"] = s
    return {"rows": rows, "methods": methods, "group": group, "note": status_note, "T": T, "P": P,
            "wl": wl, "env": env, "autotune": autotune, "agents": agents, "out_dir": out_dir}


# ------------------------------------------------------------------ helpers

def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fmt(x, nd=2, suffix=""):
    return "n/a" if x is None else f"{x:.{nd}f}{suffix}"


def spread3(vals, nd=2):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return fmt(vals[0], nd)
    return f"{statistics.median(vals):.{nd}f} [{min(vals):.{nd}f}–{max(vals):.{nd}f}]"


def wls_where(d, pred):
    return [w for w, (b, s, v) in d["wl"].items() if pred(b, s, v)]


def speedup(d, m, wls):
    T = d["T"]
    return gmean([T[BASE][w] / T[m][w] for w in wls if w in T.get(m, {}) and w in T.get(BASE, {})])


def non_ml(d):
    return [m for m in d["methods"] if d["group"][m] in NON_ML_GROUPS and m in d["T"]]


def best_other_non_ml(d, w, exclude):
    ts = [d["T"][o][w] for o in non_ml(d) if o != exclude and w in d["T"][o]]
    return min(ts) if ts else None


def win_rate(d, m, wls):
    wins = tot = 0
    for w in wls:
        t = d["T"].get(m, {}).get(w)
        b = best_other_non_ml(d, w, m)
        if t is None or b is None:
            continue
        tot += 1
        wins += t < b
    return wins / tot if tot else None


def n_failed(d, m, wls):
    return sum(1 for w in wls if w not in d["T"].get(m, {}))


def median_pct(d, m, wls):
    v = [d["P"][m][w] for w in wls if w in d["P"].get(m, {}) and d["P"][m][w] is not None]
    return statistics.median(v) if v else None


def autotune_labels(d):
    """{'grid': label, 'random': {seed: label}} for the measured v2 configs."""
    at = d["autotune"]
    if not at:
        return None

    def lab(cfg):
        return "human_v2_tuned[" + ",".join(f"{k}={v}" for k, v in sorted(cfg.items())) + "]" if cfg else None

    return {"grid": lab(at["grid"]["cfg"]), "random": {s: lab(r["cfg"]) for s, r in at["random"].items()}}


def agent_runs(d, mode):
    return sorted(k for k, s in d["agents"].items() if s["mode"] == mode and k in d["T"])


# ------------------------------------------------------------------ tables

def table3(d):
    contest = wls_where(d, lambda b, s, v: s in CONTEST)
    n_contest = len(contest)
    out = ["## Table 3: Main result (contest workloads)", "",
           f"Speedup = geometric mean over the {n_contest} contest workloads of T(torch_batched) / T(method). "
           "Win rate = share of contest workloads where the method beats the best *other* non-ML method "
           "(human kernels, autotuned v2, FLA). Rows with several runs show median [min–max] across seeds. "
           "N = timed calls per workload × workloads.", "",
           "| Method | Group | Speedup vs PyTorch | Win rate vs best non-ML | Median % of peak BW | N | Search budget |",
           "|---|---|---|---|---|---|---|"]

    def single(m, label=None, budget="—"):
        if m not in d["T"]:
            out.append(f"| {label or m} | {d['group'].get(m, '')} | {d['note'].get(m, 'no results')} | | | | {budget} |")
            return
        nf = n_failed(d, m, contest)
        ns =[r["n"] for r in d["rows"] if r["method"] == m and r["n"]]
        nlabel = f"{int(statistics.median(ns))} × {n_contest - nf}" if ns else "n/a"
        fail = f" ({nf} failed)" if nf else ""
        wr = win_rate(d, m, contest)
        out.append(f"| {label or m} | {d['group'][m]} | {fmt(speedup(d, m, contest))}{fail} | "
                   f"{'n/a' if wr is None else f'{wr:.0%}'} | {fmt(median_pct(d, m, contest), 1)} | {nlabel} | {budget} |")

    def multi(label, group, ms, budget):
        ms = [m for m in ms if m in d["T"]]
        if not ms:
            out.append(f"| {label} | {group} | no results | | | | {budget} |")
            return
        wrs = [win_rate(d, m, contest) for m in ms]
        ns = [r["n"] for r in d["rows"] if r["method"] in ms and r["n"]]
        nlabel = f"{int(statistics.median(ns))} × {n_contest} each" if ns else "n/a"
        out.append(f"| {label} ({len(ms)} run{'s' if len(ms) != 1 else ''}) | {group} | {spread3([speedup(d, m, contest) for m in ms])} | "
                   f"{spread3([w * 100 for w in wrs if w is not None], 0)}% | "
                   f"{spread3([median_pct(d, m, contest) for m in ms], 1)} | {nlabel} | {budget} |")

    for m in ["torch_reference", BASE, "fla_triton", "flashinfer", "human_v0_naive", "human_v1_warp", "human_v2_tuned"]:
        if m in d["group"]:
            single(m, budget="hand-written" if m.startswith("human") else "—")
    labs = autotune_labels(d)
    at = d["autotune"]
    if labs:
        single(labs["grid"], f"autotune grid best {labs['grid'][len('human_v2_tuned'):]}",
               f"{at['n_configs']} configs, {at['grid']['wall_s'] / 60:.1f} min (oracle)")
        walls = [r["wall_s"] for r in at["random"].values()]
        multi("autotune random search", "autotune", list(labs["random"].values()),
              f"{at['budget']} configs, {statistics.median(walls) / 60:.1f} min (median)")
    for mode, lab in (("seeded", "AI agent, seeded (from v2)"), ("full", "AI agent, full (from v0)")):
        runs = agent_runs(d, mode)
        walls = [d["agents"][r]["wall_s"] for r in runs]
        its = sorted({d["agents"][r]["iterations"] for r in runs})
        budget = f"{'/'.join(map(str, its))} Gemini calls, {statistics.median(walls) / 60:.1f} min (median)" if runs else "—"
        multi(lab, "agent", runs, budget)
    if "copy_bound" in d["group"]:
        single("copy_bound", "state copy only (PyTorch copy_, reference point)")
    out += ["", "**Per run** (search score = what the search saw on the 3 tuning workloads, 2 × 20 calls; "
                "final = this table's measurement, 90 calls):", "",
            "| Run | Search score (seed → best) | Final speedup, tuning workloads | Final speedup, all contest | Win rate | Correct candidates |",
            "|---|---|---|---|---|---|"]
    tune = wls_where(d, lambda b, s, v: s == "tune")
    for k, s in sorted(d["agents"].items()):
        if k not in d["T"]:
            continue
        wr = win_rate(d, k, contest)
        out.append(f"| agent {k} | {s['seed_score']:.3f} → {s['best_score']:.3f} | {fmt(speedup(d, k, tune))} | "
                   f"{fmt(speedup(d, k, contest))} | {'n/a' if wr is None else f'{wr:.0%}'} | "
                   f"{s['n_correct']}/{s['n_candidates']} |")
    if labs:
        for seed, lab in sorted(labs["random"].items()):
            if lab in d["T"]:
                r = at["random"][seed]
                wr = win_rate(d, lab, contest)
                out.append(f"| autotune random seed {seed} | → {r['score']:.3f} | {fmt(speedup(d, lab, tune))} | "
                           f"{fmt(speedup(d, lab, contest))} | {'n/a' if wr is None else f'{wr:.0%}'} | "
                           f"{r['timed_candidates']} configs |")
    return out


def table4(d):
    labs = autotune_labels(d)
    sizes = sorted({b for w, (b, s, v) in d["wl"].items() if s in CONTEST})
    out = ["## Table 4: Ablation (human kernel steps): % of peak memory bandwidth by batch size", "",
           "Median over the contest workloads at each batch size. Higher is better.", "",
           "| Step | " + " | ".join(f"B={b}" for b in sizes) + " | Speedup vs PyTorch |",
           "|---|" + "---|" * (len(sizes) + 1)]
    rows = [("v0 naive (one thread per row)", "human_v0_naive"), ("v1 warp per row", "human_v1_warp"),
            ("v2 default (W4 R4 S1)", "human_v2_tuned")]
    if labs:
        by_lab = {}
        for seed, lab in sorted(labs["random"].items()):
            by_lab.setdefault(lab, []).append(seed)
        for lab, seeds in by_lab.items():
            rows.append((f"v2 random-search best, seed(s) {','.join(seeds)} {lab[len('human_v2_tuned'):]}", lab))
        rows.append((f"v2 grid best {labs['grid'][len('human_v2_tuned'):]}", labs["grid"]))
        abl = [m for m in d["methods"] if d["group"][m] == "ablation"]
        for m in abl:
            rows.append((f"grid best with STREAMING flipped {m[len('human_v2_tuned'):]}", m))
    contest = wls_where(d, lambda b, s, v: s in CONTEST)
    for label, m in rows:
        cells = []
        for b in sizes:
            ws = wls_where(d, lambda bb, s, v, b=b: bb == b and s in CONTEST)
            cells.append(fmt(median_pct(d, m, ws), 1))
        out.append(f"| {label} | " + " | ".join(cells) + f" | {fmt(speedup(d, m, contest))} |")
    return out


def table5(d):
    labs = autotune_labels(d)
    key = ["fla_triton", "human_v2_tuned"] + ([labs["grid"]] if labs else []) + sorted(d["agents"])
    key = [m for m in key if m in d["T"]]
    name = {m: (f"autotune grid {m[len('human_v2_tuned'):]}" if labs and m == labs["grid"] else m) for m in key}
    out = ["## Table 5: Transfer to unseen inputs, and failures", "",
           "### 5a. Speedup vs PyTorch by split (the search only saw the 3 tuning workloads)", "",
           "| Method | Tuning (seen) | Held-out contest | Extra sizes 3/33/100/768 |", "|---|---|---|---|"]
    for m in key:
        out.append(f"| {name[m]} | {fmt(speedup(d, m, wls_where(d, lambda b, s, v: s == 'tune')))} | "
                   f"{fmt(speedup(d, m, wls_where(d, lambda b, s, v: s == 'contest')))} | "
                   f"{fmt(speedup(d, m, wls_where(d, lambda b, s, v: s == 'extra')))} |")
    sizes = sorted({b for (b, s, v) in d["wl"].values() if s in CONTEST | {"extra"}})
    out += ["", "### 5b. Speedup vs PyTorch by batch size (geometric mean over workloads of that size)", "",
            "| Method | " + " | ".join(f"B={b}" for b in sizes) + " |", "|---|" + "---|" * len(sizes)]
    for m in key:
        out.append(f"| {name[m]} | " + " | ".join(
            fmt(speedup(d, m, wls_where(d, lambda bb, s, v, b=b: bb == b and s in CONTEST | {'extra'})))
            for b in sizes) + " |")
    out += ["", "### 5c. Worst case of each AI kernel vs the best non-ML method", "",
            "| AI kernel | Worst workload | T(best non-ML) / T(AI) | Median over all workloads |", "|---|---|---|---|"]
    allw = wls_where(d, lambda b, s, v: s in CONTEST | {"extra"})
    for m in sorted(d["agents"]):
        if m not in d["T"]:
            continue
        rel = []
        for w in allw:
            b = best_other_non_ml(d, w, m)
            if w in d["T"][m] and b:
                rel.append((b / d["T"][m][w], w))
        if rel:
            worst = min(rel)
            bb, s, v = d["wl"][worst[1]]
            out.append(f"| {m} | B={bb} ({s}) | {worst[0]:.2f} | {statistics.median(x for x, _ in rel):.2f} |")
    out += ["", "### 5d. Correctness failures", ""]
    fails = [r for r in d["rows"] if r["status"] in ("incorrect", "error") and r.get("workload")]
    corr_path = os.path.join(d["out_dir"], "correctness.csv")
    n_corr = 0
    if os.path.exists(corr_path):
        with open(corr_path) as f:
            corr = list(csv.DictReader(f))
        n_corr = len(corr)
        fails += [dict(r, source="correctness.csv") for r in corr if r["status"] != "ok"]
    n_checked = sum(1 for r in d["rows"] if r.get("workload") and r["status"] != "unavailable")
    if not fails:
        out.append(f"No correctness failures: {n_checked} method × workload checks in latency.csv"
                   + (f" and {n_corr} in correctness.csv" if n_corr else "") + " all passed (atol = rtol = 0.01).")
    else:
        out += ["| Method | B | Variant | Status | Error |", "|---|---|---|---|---|"]
        for r in fails[:40]:
            out.append(f"| {r['method']} | {r['batch_size']} | {r.get('variant', '')} | {r['status']} | "
                       f"{str(r.get('error', ''))[:120].replace('|', '/')} |")
    unavail = {m: n for m, n in d["note"].items()}
    if unavail:
        out += ["", "Methods that could not run here: " + "; ".join(f"**{m}**: {n[:200]}" for m, n in unavail.items())]
    others = [p for p in glob.glob(os.path.join(REPO, "results", "*", "latency.csv"))
              if os.path.dirname(p) != os.path.abspath(d["out_dir"]) and "_quick" not in p]
    if others:
        out += ["", "### 5e. Other GPUs (hardware transfer, no re-tuning)", "",
                "| Method | " + " | ".join(os.path.basename(os.path.dirname(p)) for p in others) + " |",
                "|---|" + "---|" * len(others)]
        od = [load(os.path.dirname(p)) for p in others]
        for m in key:
            cells = []
            for o in od:
                cw = wls_where(o, lambda b, s, v: s in CONTEST)
                cells.append(fmt(speedup(o, m, cw)) if m in o["T"] else "n/a")
            out.append(f"| {name[m]} | " + " | ".join(cells) + " |")
    return out


def _prices():
    sys.path.insert(0, os.path.join(REPO, "agent"))
    try:
        import agent_stats

        return agent_stats.PRICE_PER_1M_INPUT, agent_stats.PRICE_PER_1M_OUTPUT
    except Exception:
        return None, None


def table6(d):
    contest = wls_where(d, lambda b, s, v: s in CONTEST)
    pin, pout = _prices()
    out = ["## Table 6: Cost of each search, and break-even N*", "",
           "Actual cost is $0 (free Gemini tier, free GPU). Paid-equivalent = measured tokens × paid-tier price "
           "(agent/agent_stats.py). Saved/call = mean over contest workloads of the time saved per kernel call. "
           "N* = search wall clock ÷ saved/call (how many calls until the search pays for itself); "
           "'never' = not faster on average. †Second comparison: for the AI agent, the best *other* non-ML "
           "method on each workload (the fair test); for the autotuner, v2's hand-picked default config "
           "(what tuning improves on).", "",
           "| Search | Calls / configs | Tokens (prompt + completion) | Wall clock | Paid-equivalent $ | "
           "Saved/call vs PyTorch | N* vs PyTorch | Saved/call vs reference† | N* vs reference† |",
           "|---|---|---|---|---|---|---|---|---|"]

    def savings(m, wall_s, vs_default=False):
        T = d["T"]
        vs_pt = [T[BASE][w] - T[m][w] for w in contest if w in T.get(m, {}) and w in T.get(BASE, {})]
        if vs_default:
            ref = T.get("human_v2_tuned", {})
            vs_nm = [ref[w] - T[m][w] for w in contest if w in T.get(m, {}) and w in ref]
        else:
            vs_nm = [best_other_non_ml(d, w, m) - T[m][w] for w in contest
                     if w in T.get(m, {}) and best_other_non_ml(d, w, m)]
        cells = []
        for v in (vs_pt, vs_nm):
            if not v:
                cells += ["n/a", "n/a"]
                continue
            s = statistics.mean(v)
            cells += [f"{s:.1f} µs", "never" if s <= 0 else f"{wall_s / (s * 1e-6):,.0f}"]
        return cells

    for k, s in sorted(d["agents"].items()):
        cost = "TODO (price)" if pin is None or pout is None else \
            f"{s['prompt_tokens'] / 1e6 * pin + s['completion_tokens'] / 1e6 * pout:.4f}"
        cells = savings(k, s["wall_s"]) if k in d["T"] else ["n/a"] * 4
        out.append(f"| agent {k} | {s['llm_calls']} calls | {s['prompt_tokens']:,} + {s['completion_tokens']:,} | "
                   f"{s['wall_s'] / 60:.1f} min | {cost} | " + " | ".join(cells) + " |")
    labs = autotune_labels(d)
    if labs:
        at = d["autotune"]
        out.append(f"| autotune grid (oracle) | {at['n_configs']} configs | — | {at['grid']['wall_s'] / 60:.1f} min | 0 | "
                   + " | ".join(savings(labs["grid"], at["grid"]["wall_s"], True) if labs["grid"] in d["T"] else ["n/a"] * 4) + " |")
        for seed, lab in sorted(labs["random"].items()):
            r = at["random"][seed]
            out.append(f"| autotune random seed {seed} | {r['timed_candidates']} configs | — | {r['wall_s'] / 60:.1f} min | 0 | "
                       + " | ".join(savings(lab, r["wall_s"], True) if lab in d["T"] else ["n/a"] * 4) + " |")
    out += ["", "Agent wall clock includes Gemini response time; autotune wall clock is measurement time only "
                "(no LLM). Tokens are measured from the Gemini API's usage field."]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(REPO, "results", "tesla_t4"), help="results/<tag> folder")
    args = ap.parse_args()
    d = load(args.results)
    env = d["env"]
    head = [f"# Tables: {env.get('gpu', '?')} ({env.get('platform', '?')}), {env.get('date', '')}, "
            f"commit {env.get('git_commit', '?')}", "",
            f"Timing: {env.get('timing', '?')}. Correctness: atol = rtol = 0.01 on both outputs.", ""]
    if env.get("quick"):
        head += ["> **QUICK RUN: pipeline check only, not for the report.**", ""]
    parts = head
    for t in (table3, table4, table5, table6):
        try:
            parts += t(d) + [""]
        except Exception as e:  # one broken table should not hide the others
            parts += [f"## {t.__name__}: could not build ({type(e).__name__}: {e})", ""]
    path = os.path.join(args.results, "tables.md")
    with open(path, "w") as f:
        f.write("\n".join(parts))
    print("\n".join(parts))
    print(f"\nWrote {os.path.relpath(path, REPO)}")


if __name__ == "__main__":
    main()
