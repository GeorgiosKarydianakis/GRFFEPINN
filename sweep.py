#!/usr/bin/env python
"""
sweep.py -- one run per element of the Cartesian product of ALL lists in config.py, executed one at a time.

Each run is a separate `python main.py ...` process (clean memory / JIT cache per run); a summary row is appended
to <out-dir>/sweep_results.csv after every run.  Runs whose results.json already exists are skipped (use --force to redo).
    python sweep.py --dry-run          # list the runs, do nothing
    python sweep.py                    # run them all, one after the other
    python sweep.py --no-cycle-plots   # faster: skip the per-cycle figures
"""
from __future__ import annotations
import argparse
import csv
import gc
import importlib
import itertools
import json
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main as runner

CSV_FIELDS = ["run", "status", "wall_s"] + runner.PARAM_KEYS + ["final_pde", "final_far", "final_znajek", "final_bc", "final_total"]

def expand(config) -> list[dict]:
    """All parameter combinations (Cartesian product of every list in `config`); invalid ones are skipped."""
    runs = []
    for conf in config.CONF:
        keys = [k for k in runner.PARAM_KEYS if k != "conf"]
        axes = [runner.config_values(k, conf, config) for k in keys]
        for combo in itertools.product(*axes):
            p = dict(zip(keys, combo)); p["conf"] = conf
            p["phase_a"], p["phase_b"] = tuple(p["phase_a"]), tuple(p["phase_b"])
            try:
                runner.validate(p)
            except ValueError as e:
                print(f"[skip] {e}: {p}")
                continue
            runs.append({k: p[k] for k in runner.PARAM_KEYS})
    return runs

def cli_args(p: dict) -> list[str]:
    """Parameter dict -> main.py command-line flags."""
    args = []
    for k in runner.PARAM_KEYS:
        v = p[k]
        args.append("--" + k.replace("_", "-"))
        args.extend([str(x) for x in v] if isinstance(v, (tuple, list)) else [repr(v) if isinstance(v, float) else str(v)])
    return args

def csv_row(name, status, wall, p, results) -> dict:
    row = {"run": name, "status": status, "wall_s": f"{wall:.1f}", **{k: (" ".join(p[k]) if isinstance(p[k], tuple) else p[k]) for k in runner.PARAM_KEYS}}
    fin = (results or {}).get("final", {})
    for k in ("pde", "far", "znajek", "bc", "total"):
        row[f"final_{k}"] = fin.get(k, "")
    return row

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sweep.py", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                 description="One run per element of the Cartesian product of all lists in config.py "
                                             "(executed one at a time).")
    ap.add_argument("--config", default="config", help="module holding the parameter lists")
    ap.add_argument("--out-dir", default=None, help="parent directory of the run folders (default: OUT_DIR of the config)")
    ap.add_argument("--dry-run", action="store_true", help="only list the runs")
    ap.add_argument("--force", action="store_true", help="re-run even if results.json already exists")
    ap.add_argument("--stop-on-error", action="store_true", help="abort the sweep at the first failed run")
    ap.add_argument("--max-runs", type=int, default=None, help="only execute the first N runs")
    ap.add_argument("--inprocess", action="store_true", help="run inside this process instead of one subprocess per run")
    ap.add_argument("--quiet", action="store_true", help="do not echo the runs' output (it is always saved in <run>/log.txt)")
    ap.add_argument("--plots", action=argparse.BooleanOptionalAction, default=None, help="write figures (default: config)")
    ap.add_argument("--cycle-plots", action=argparse.BooleanOptionalAction, default=None, help="per-cycle figures (default: config)")
    ap.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=None, help="write models.eqx (default: config)")
    ap.add_argument("--ansatze", action=argparse.BooleanOptionalAction, default=None, help="hard BCs in the models (True) vs soft BC losses (False); default: config")
    ns = ap.parse_args(argv)

    config = importlib.import_module(ns.config)
    out_dir = pathlib.Path(ns.out_dir or config.OUT_DIR)
    runs = expand(config)
    if ns.max_runs is not None:
        runs = runs[:ns.max_runs]
    print(f"{len(runs)} run(s) -> {out_dir}")
    for i, p in enumerate(runs, 1):
        print(f"  [{i:>3}] {runner.run_name(p)}  " + " ".join(f"{k}={p[k]}" for k in runner.PARAM_KEYS if k in ("conf", "a", "r0", "nu", "seed")))
    if ns.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "sweep_results.csv"
    new_csv = not csv_path.exists()
    n_ok = n_fail = n_skip = 0
    t_sweep = time.time()
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_csv:
            writer.writeheader()
        for i, p in enumerate(runs, 1):
            name = runner.run_name(p, ansatze=ns.ansatze)
            res_file = out_dir / name / "results.json"
            if res_file.exists() and not ns.force:
                print(f"\n[{i}/{len(runs)}] {name}: already exists, skipping")
                n_skip += 1
                continue
            print(f"\n[{i}/{len(runs)}] {name}", flush=True)
            t0 = time.time(); results, status = None, "ok"
            if ns.inprocess:
                try:
                    results = runner.run(p, out_dir=str(out_dir), name=name, plots=ns.plots,
                                         cycle_plots=ns.cycle_plots, save_model_=ns.save_model, ansatze=ns.ansatze)
                except Exception as e:                      # keep sweeping
                    status = f"failed: {type(e).__name__}: {e}"
                finally:
                    gc.collect()
                    try:
                        import jax; jax.clear_caches()
                    except Exception:
                        pass
            else:
                cmd = [sys.executable, str(HERE / "main.py"), *cli_args(p), "--out-dir", str(out_dir), "--name", name]
                for flag, val in (("plots", ns.plots), ("cycle-plots", ns.cycle_plots), ("save-model", ns.save_model), ("ansatze", ns.ansatze)):
                    if val is not None:
                        cmd.append(f"--{flag}" if val else f"--no-{flag}")
                proc = subprocess.run(cmd, cwd=HERE, stdout=subprocess.DEVNULL if ns.quiet else None, stderr=subprocess.DEVNULL if ns.quiet else None)
                if proc.returncode != 0:
                    status = f"failed: exit code {proc.returncode} (see {name}/log.txt)"
                elif res_file.exists():
                    results = json.loads(res_file.read_text())
                else:
                    status = "failed: no results.json"
            wall = time.time() - t0
            if status == "ok": n_ok += 1
            else: n_fail += 1
            writer.writerow(csv_row(name, status, wall, p, results)); fh.flush()
            print(f"[{i}/{len(runs)}] {name}: {status}  ({wall / 60:.1f} min)", flush=True)
            if status != "ok" and ns.stop_on_error:
                break
    print(f"\nSweep finished in {(time.time() - t_sweep) / 60:.1f} min: {n_ok} ok, {n_fail} failed, {n_skip} skipped.  Summary: {csv_path}")
    return 1 if n_fail else 0

if __name__ == "__main__":
    sys.exit(main())
