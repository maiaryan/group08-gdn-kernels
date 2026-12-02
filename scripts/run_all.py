"""THE ONE COMMAND: benchmark every method on every workload, then build all tables and figures.

    python scripts/run_all.py                    # full run on this GPU -> results/<gpu>/
    python scripts/run_all.py --quick            # fast check (one workload per batch size, fewer calls)
    python scripts/run_all.py --tag kaggle_t4    # write to results/kaggle_t4/ instead (a second run on the same GPU type)

Methods: the baselines (PyTorch reference, batched PyTorch, FLA, FlashInfer, state copy), our human kernels
v0/v1/v2, the autotuner's winning v2 configs (from autotune_best.json), and every AI kernel in kernels/ai/.
Workloads: all contest workloads (tune + held-out) plus the extra batch sizes 3, 33, 100, 768.
Timing: cold L2, 3 trials x 30 calls (n = 90) per method and workload; median, p25, p75 reported.

Each method runs in its OWN process (like the agent's candidates), so a kernel that crashes the GPU cannot
spoil the other methods. Finished methods are saved in results/<tag>/runs/<method>.csv and skipped on a
re-run, so adding a new AI kernel later only times that kernel (use --fresh to re-measure everything).

Writes results/<tag>/: env.json, latency.csv, runs/*.csv, then calls make_tables.py (tables.md) and
make_figures.py (fig_*.png).
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

BASELINES = ["torch_reference", "torch_batched", "fla_triton", "flashinfer", "copy_bound"]
HUMANS = ["human_v0_naive", "human_v1_warp", "human_v2_tuned"]
WORKER_TIMEOUT_S = 3600


def platform_name():
    if os.path.isdir("/kaggle/working"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/content"):
        return "colab"
    return "other"


def cfg_label(cfg: dict) -> str:
    """Same label baselines.human() gives a configured v2 kernel, e.g. human_v2_tuned[ROWS=1,STREAMING=0,WARPS=8]."""
    return "human_v2_tuned[" + ",".join(f"{k}={v}" for k, v in sorted(cfg.items())) + "]"


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def method_specs(autotune_json: str) -> list:
    """Everything to benchmark, in table order. Each spec is a small dict a worker process can rebuild."""
    specs = [{"name": n, "build": n} for n in BASELINES + HUMANS]
    if os.path.exists(autotune_json):
        with open(autotune_json) as f:
            at = json.load(f)
        cfgs = [at["grid"]["cfg"]] + [r["cfg"] for r in at["random"].values()]
        seen = set()
        for cfg in cfgs:
            if cfg and cfg_label(cfg) not in seen:
                seen.add(cfg_label(cfg))
                specs.append({"name": cfg_label(cfg), "build": "human_v2_tuned", "cfg": cfg, "group": "autotune"})
        g = at["grid"]["cfg"]
        if g:  # ablation: the grid winner with streaming loads flipped
            flip = dict(g, STREAMING=1 - int(g["STREAMING"]))
            if cfg_label(flip) not in seen:
                specs.append({"name": cfg_label(flip), "build": "human_v2_tuned", "cfg": flip, "group": "ablation"})
    else:
        print(f"[run_all] WARNING: {autotune_json} not found: autotune rows are skipped "
              f"(run scripts/autotune_baseline.py first)")
    for path in sorted(glob.glob(os.path.join(REPO, "kernels", "ai", "*.py"))):
        if "_prev" in os.path.basename(path):
            continue  # an interrupted run's leftover, never a real result
        specs.append({"name": os.path.splitext(os.path.basename(path))[0], "path": os.path.relpath(path, REPO)})
    return specs


# ------------------------------------------------------------------ worker: one method, all workloads

def worker(spec: dict, out_csv: str, quick: bool):
    from gdn import baselines
    from gdn.bench import evaluate, reference_outputs, write_csv
    from gdn.workloads import get_workloads, make_inputs

    import torch

    extra = {"cfg": json.dumps(spec.get("cfg")) if spec.get("cfg") else "", "platform": platform_name()}
    try:
        if "path" in spec:
            m = baselines.build(os.path.join(REPO, spec["path"]))
        elif spec.get("cfg"):
            m = baselines.human(spec["build"], spec["cfg"])
        else:
            m = baselines.build(spec["build"])
        if spec.get("group"):
            m.group = spec["group"]
        m.name = spec["name"]
    except baselines.Unavailable as e:
        write_csv([{"method": spec["name"], "group": spec.get("group", ""), "status": "unavailable",
                    "error": str(e)[:500], **extra}], out_csv)
        print(f"  UNAVAILABLE: {e}")
        return
    except Exception as e:  # e.g. a compile error
        write_csv([{"method": spec["name"], "group": spec.get("group", ""), "status": "error",
                    "error": f"build failed: {type(e).__name__}: {str(e)[:400]}", **extra}], out_csv)
        print(f"  BUILD ERROR: {type(e).__name__}: {e}")
        return

    wls = get_workloads(include_extra=True)
    if quick:
        seen, picked = set(), []
        for w in wls:
            if w.batch_size not in seen:
                seen.add(w.batch_size)
                picked.append(w)
        wls = picked
    iters, trials = (10, 1) if quick else (30, 3)
    rows = []
    for i, w in enumerate(wls):
        x = make_inputs(w)
        ref = reference_outputs(x)
        r = evaluate(m, w, x=x, ref=ref, iters=iters, trials=trials)
        r.update(extra)
        rows.append(r)
        del x, ref
        torch.cuda.empty_cache()
        print(f"\r  {i + 1}/{len(wls)} workloads", end="", flush=True)
    print()
    write_csv(rows, out_csv)
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        print(f"  {len(bad)} workload(s) not ok, e.g. B={bad[0]['batch_size']}: {bad[0]['status']} {bad[0]['error'][:150]}")


# ------------------------------------------------------------------ parent: orchestrate

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="one workload per batch size, 10 calls: a pipeline check only")
    ap.add_argument("--tag", default=None, help="results folder name (default: the GPU, e.g. tesla_t4)")
    ap.add_argument("--fresh", action="store_true", help="re-measure methods that already have results")
    ap.add_argument("--methods", nargs="*", default=None, help="only these method names (default: all)")
    ap.add_argument("--autotune-json", default=None,
                    help="autotune winners to benchmark (default: results/<tag>/autotune_best.json, "
                         "else results/tesla_t4/autotune_best.json, i.e. the configs tuned on the T4)")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out-csv", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        worker(json.loads(args.worker), args.out_csv, args.quick)
        return

    if not os.path.isdir(os.environ.get("FIB_DATASET_PATH", "")):
        sys.exit("FIB_DATASET_PATH is not set to the dataset folder (run notebook Cell 2 first)")

    from gdn import hw

    tag = args.tag or hw.gpu_tag()
    if args.quick:
        tag += "_quick"  # never mix a quick check with real results
    out = os.path.join(REPO, "results", tag)
    runs_dir = os.path.join(out, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    # Don't silently mix two platforms' measurements in one folder (e.g. Colab T4 and Kaggle T4).
    env_path = os.path.join(out, "env.json")
    if os.path.exists(env_path) and not args.fresh:
        with open(env_path) as f:
            old = json.load(f)
        if old.get("platform") not in (None, platform_name()) and glob.glob(os.path.join(runs_dir, "*.csv")):
            sys.exit(f"[run_all] results/{tag}/ already has measurements from {old.get('platform')}, and this is "
                     f"{platform_name()}. Use --tag <new name> for a separate folder, or --fresh to re-measure all.")

    autotune_json = args.autotune_json or next(
        (p for p in [os.path.join(out.replace("_quick", ""), "autotune_best.json"),
                     os.path.join(REPO, "results", "tesla_t4", "autotune_best.json")] if os.path.exists(p)), "")
    specs = method_specs(autotune_json)
    if args.methods:
        specs = [s for s in specs if s["name"] in args.methods]

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=REPO).stdout.strip()
    except Exception:
        commit = ""
    env = dict(hw.env_info(), platform=platform_name(), date=time.strftime("%Y-%m-%d %H:%M"), git_commit=commit,
               tag=tag, quick=args.quick, autotune_json=os.path.relpath(autotune_json, REPO) if autotune_json else "",
               timing="quick: 1 x 10 calls" if args.quick else "3 trials x 30 calls (n = 90), cold L2, median")
    with open(env_path, "w") as f:
        json.dump(env, f, indent=2)

    print(f"[run_all] {len(specs)} methods -> results/{tag}/  ({env['gpu']}, {platform_name()})")
    t_all = time.time()
    for i, spec in enumerate(specs):
        out_csv = os.path.join(runs_dir, safe(spec["name"]) + ".csv")
        if os.path.exists(out_csv) and not args.fresh:
            print(f"[{i + 1}/{len(specs)}] {spec['name']}: already measured (skip; --fresh to redo)")
            continue
        print(f"[{i + 1}/{len(specs)}] {spec['name']}", flush=True)
        t0 = time.time()
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec), "--out-csv", out_csv]
        if args.quick:
            cmd.append("--quick")
        try:
            p = subprocess.run(cmd, cwd=REPO, timeout=WORKER_TIMEOUT_S)
            failed = p.returncode != 0 or not os.path.exists(out_csv)
            why = f"worker exited with code {p.returncode}"
        except subprocess.TimeoutExpired:
            failed, why = True, f"timeout after {WORKER_TIMEOUT_S} s"
        if failed:
            from gdn.bench import write_csv

            write_csv([{"method": spec["name"], "group": spec.get("group", ""), "status": "error",
                        "error": why, "platform": platform_name()}], out_csv)
            print(f"  FAILED: {why}")
        print(f"  ({time.time() - t0:.0f} s)")

    # latency.csv = every method's rows together (only methods still in the list, in table order)
    from gdn.bench import write_csv

    rows = []
    for spec in method_specs(autotune_json):
        p = os.path.join(runs_dir, safe(spec["name"]) + ".csv")
        if os.path.exists(p):
            with open(p) as f:
                rows += list(csv.DictReader(f))
    write_csv(rows, os.path.join(out, "latency.csv"))
    print(f"\n[run_all] wrote results/{tag}/latency.csv ({len(rows)} rows) in {(time.time() - t_all) / 60:.1f} min")

    for script in ("make_tables.py", "make_figures.py"):
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", script), "--results", out], cwd=REPO)


if __name__ == "__main__":
    main()
