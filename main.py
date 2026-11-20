#!/usr/bin/env python
"""
main.py -- one run of the GRFFEPINN workflow (sample -> build nets -> supervised pre-training -> alternating second-order cycles -> plots -> save).

Every parameter is an optional flag; if a flag is omitted its default is the FIRST entry of the matching list in config.py.  Examples:
    python main.py --help
    python main.py  # all defaults from config.py
    python main.py --conf MONO --a 0.95 --n-cycles 10
    python main.py --conf PARA --r0 5 --nu 0.5 --lambda-znajek 1.0 --no-cycle-plots
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import config as cfg

PHASE_MODELS = ("psi", "omega", "i")

# ── Parameter specification (single source of truth for main.py and sweep.py) ───────────────────
# dest = key in config.PARAMS = flag name (underscores -> dashes)
SPEC = [
    dict(dest="conf", type=str, choices=["MONO", "PARA"], help="configuration: split monopole or paraboloidal"),
    dict(dest="M", type=float, help="black-hole mass M"),
    dict(dest="a", type=float, help="spin a/M (the physical spin is a = value * M)"),
    dict(dest="r0", type=float, by_conf=True, help="paraboloid r_0 (r_0 -> infinity for the monopole)"),
    dict(dest="nu", type=float, by_conf=True, help="paraboloid shape parameter nu"),
    dict(dest="n_hidden", type=int, help="width of each hidden layer"),
    dict(dest="num_layers", type=int, help="number of hidden layers"),
    dict(dest="seed", type=int, help="PRNG seed (weights + collocation points)"),
    dict(dest="n_pde", type=int, help="number of interior collocation points"),
    dict(dest="n_far", type=int, help="number of far-field points"),
    dict(dest="n_r", type=int, help="number of horizon (Znajek) points"),
    dict(dest="n_axis", type=int, help="number of axis (μ = 1) BC points (used when ANSATZE = False)"),
    dict(dest="n_bc", type=int, help="number of u_bound(μ) BC points (used when ANSATZE = False)"),
    dict(dest="lambda_far", type=float, help="weight of the far-field loss"),
    dict(dest="lambda_znajek", type=float, help="weight of the horizon Znajek loss (0 = off)"),
    dict(dest="lambda_bc", type=float, help="weight of the BC terms (used when ANSATZE = False)"),
    dict(dest="eps_u", type=float, help="epsilon_u: u-margin of the domain / far-field / horizon points"),
    dict(dest="eps_mu", type=float, help="epsilon_mu: mu-margin of the domain"),
    dict(dest="n_pretrain", type=int, help="Adam steps of the supervised pre-training (0 = skip)"),
    dict(dest="lr_pretrain", type=float, help="pre-training learning rate"),
    dict(dest="phase_a", type=str, nargs="+", choices=PHASE_MODELS, help="models trained in phase A"),
    dict(dest="phase_b", type=str, nargs="+", choices=PHASE_MODELS, help="models trained in phase B"),
    dict(dest="n_cycles", type=int, help="number of A -> B cycles"),
    dict(dest="steps_a", type=int, help="max quasi-Newton iterations per phase-A segment"),
    dict(dest="steps_b", type=int, help="max quasi-Newton iterations per phase-B segment"),
    dict(dest="method", type=str, choices=["ssbroyden", "ssbfgs"], help="second-order method"),
    dict(dest="rtol", type=float, help="relative tolerance of the solver"),
    dict(dest="atol", type=float, help="absolute tolerance of the solver"),
]
PARAM_KEYS = [s["dest"] for s in SPEC]

def config_values(dest: str, conf: str, config=cfg):
    """List of configured values of `dest` (conf-dependent parameters use the list of that configuration)."""
    v = config.PARAMS[dest]
    return v[conf] if isinstance(v, dict) else v

def default_for(dest: str, conf: str, config=cfg):
    return config_values(dest, conf, config)[0]

class _Formatter(argparse.ArgumentDefaultsHelpFormatter):
    def _get_help_string(self, action):
        if action.default is None or action.default is argparse.SUPPRESS:
            return action.help
        return super()._get_help_string(action)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", formatter_class=_Formatter,
                                description="One run of the GRFFEPINN workflow. Omitted flags fall back to the first entry of the corresponding list in config.py.")
    g = p.add_argument_group("problem / training parameters (defaults = first entry of each list in config.py)")
    conf_default = cfg.CONF[0]
    for s in SPEC:
        flag = "--" + s["dest"].replace("_", "-")
        kw = dict(type=s["type"], help=s["help"])
        if "choices" in s: kw["choices"] = s["choices"]
        if "nargs" in s: kw["nargs"] = s["nargs"]
        if s.get("by_conf"):
            kw["default"] = None
            vals = ", ".join(f"{c}={default_for(s['dest'], c):g}" for c in ("MONO", "PARA"))
            kw["help"] = f"{s['help']} (default depends on --conf: {vals})"
        else:
            kw["default"] = default_for(s["dest"], conf_default)
        if s["dest"] in ("phase_a", "phase_b"):
            kw["default"] = list(kw["default"])
        g.add_argument(flag, **kw)
    o = p.add_argument_group("run options")
    o.add_argument("--out-dir", default=cfg.OUT_DIR, help="parent directory of the run folder")
    o.add_argument("--name", default=None, help="run-folder name (default: auto, built from the main parameters + a hash)")
    o.add_argument("--plots", action=argparse.BooleanOptionalAction, default=cfg.PLOTS, help="write the figures")
    o.add_argument("--cycle-plots", action=argparse.BooleanOptionalAction, default=cfg.CYCLE_PLOTS, help="write a figure after every cycle")
    o.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=cfg.SAVE_MODEL, help="write models.eqx")
    o.add_argument("--grid-cycle", type=int, default=cfg.GRID_CYCLE, help="plot grid of the per-cycle figures")
    o.add_argument("--grid-final", type=int, default=cfg.GRID_FINAL, help="plot grid of the final figure")
    o.add_argument("--ansatze", action=argparse.BooleanOptionalAction, default=cfg.ANSATZE, help="hard BCs in the models (True) vs soft BC losses (False)")
    return p

def resolve_params(ns: argparse.Namespace) -> dict:
    """Namespace -> plain parameter dict (conf-dependent defaults filled in, tuples for phases)."""
    p = {k: getattr(ns, k) for k in PARAM_KEYS}
    for k in ("r0", "nu"):
        if p[k] is None:
            p[k] = default_for(k, p["conf"])
    p["phase_a"], p["phase_b"] = tuple(p["phase_a"]), tuple(p["phase_b"])
    return p

def validate(p: dict) -> None:
    if p["conf"] not in ("MONO", "PARA"):
        raise ValueError(f"conf must be MONO or PARA, got {p['conf']!r}")
    if not p["M"] > 0:
        raise ValueError("M must be > 0")
    if not 0.0 <= p["a"] <= 1.0:
        raise ValueError(f"a is the spin a/M and must lie in [0, 1], got {p['a']}")
    A, B = set(p["phase_a"]), set(p["phase_b"])
    if (A | B) != set(PHASE_MODELS) or (A & B):
        raise ValueError("phase_a and phase_b must be disjoint and together cover psi, omega, i")
    if not (0 < p["eps_u"] < 0.5 and 0 < p["eps_mu"] < 0.5):
        raise ValueError("eps_u and eps_mu must lie in (0, 0.5)")
    for k in ("n_hidden", "num_layers", "n_pde", "n_far", "n_r", "n_axis", "n_bc"):
        if p[k] < 1: raise ValueError(f"{k} must be >= 1")
def run_name(p: dict, ansatze: bool | None = None) -> str:
    a = cfg.ANSATZE if ansatze is None else ansatze
    key_data = {k: p[k] for k in PARAM_KEYS}
    if not a:
        key_data["_raw_networks"] = True
    key = json.dumps(key_data, sort_keys=True, default=list)
    h = hashlib.sha1(key.encode()).hexdigest()[:8]
    return f"{p['conf']}_M{p['M']:g}_a{p['a']:g}_{p['method']}_{h}"

# ── helpers for the alternating cycles ─────────────────────────────
def split_models(models, active):
    """-> (trainable models, frozen models)."""
    act = tuple(m for n, m in zip(PHASE_MODELS, models) if n in active)
    fro = tuple(m for n, m in zip(PHASE_MODELS, models) if n not in active)
    return act, fro

def merge_models(act, fro, active):
    """Inverse of split_models: restore the (psi, omega, i) order."""
    ia, ifr = iter(act), iter(fro)
    return tuple(next(ia) if n in active else next(ifr) for n in PHASE_MODELS)

def make_second_order_solve(active, solver, max_steps, M, a, lam_far, lam_znajek, lam_bc):
    import equinox as eqx
    import optimistix as optx
    from bh_src.physics import total_loss
    def loss(p, args):
        st, fro, uμ_pde, uμ_far, uμ_R, uμ_axis, uμ_bc = args
        models = merge_models(eqx.combine(p, st), fro, active)
        return total_loss(models, uμ_pde, uμ_far, uμ_R, M, a, lam_far, lam_znajek, uμ_axis=uμ_axis, uμ_bc=uμ_bc, λ_bc=lam_bc)
    @eqx.filter_jit
    def solve(p, st, fro, uμ_pde, uμ_far, uμ_R, uμ_axis, uμ_bc):
        return optx.minimise(loss, solver, p, args=(st, fro, uμ_pde, uμ_far, uμ_R, uμ_axis, uμ_bc), max_steps=max_steps, throw=False)
    return solve

def train_cycles_second_order(models, uμ_pde, uμ_far, uμ_R, uμ_axis, uμ_bc, M, a, *, phase_a, phase_b, n_cycles, steps_a, steps_b,  method, rtol, atol, lam_far, lam_znajek, lam_bc, on_cycle_end=None):
    import numpy as np
    import equinox as eqx
    from bh_src.physics import total_loss_aux
    from bh_src.training import _make_solver
    solver = _make_solver(method=method, rtol=rtol, atol=atol)
    phases = [dict(label=label, names=tuple(names), n=n,
                   solve=make_second_order_solve(tuple(names), solver, n, M, a, lam_far, lam_znajek, lam_bc))
              for label, names, n in (("A", phase_a, steps_a), ("B", phase_b, steps_b)) if n > 0]
    rows, t0 = [], time.time()
    for cycle in range(1, n_cycles + 1):
        print(f"\nCycle {cycle}/{n_cycles}", flush=True)
        for ph in phases:
            names = ph["names"]
            act, fro = split_models(models, names)
            p, st = eqx.partition(act, eqx.is_inexact_array)
            sol = ph["solve"](p, st, fro, uμ_pde, uμ_far, uμ_R, uμ_axis, uμ_bc)
            models = merge_models(eqx.combine(sol.value, st), fro, names)
            _, comps = total_loss_aux(models, uμ_pde, uμ_far, uμ_R, M, a, lam_far, lam_znajek, uμ_axis=uμ_axis, uμ_bc=uμ_bc, λ_bc=lam_bc)
            l = np.asarray(comps)  # [pde, far, znajek, bc, total]
            n_done = sol.stats.get("num_steps", "?")
            rows.append((cycle, ph["label"], *map(float, l)))
            print(f"  Phase {ph['label']} {names}: {n_done}/{ph['n']} steps | PDE {l[0]:.3e} | far {l[1]:.3e} | "
                  f"Znajek {l[2]:.3e} | BC {l[3]:.3e} | total {l[4]:.3e} | {(time.time() - t0) / 60:.1f} min", flush=True)
        if on_cycle_end is not None:
            on_cycle_end(cycle, models)
    return models, rows

# ── the run ─────────────────────────────────────────────────────────────────────────────────────
def run(p: dict, *, out_dir=None, name=None, plots=None, cycle_plots=None, save_model_=None, grid_cycle=None, grid_final=None, ansatze=None) -> dict:
    out_dir = cfg.OUT_DIR if out_dir is None else out_dir
    plots = cfg.PLOTS if plots is None else plots
    cycle_plots = cfg.CYCLE_PLOTS if cycle_plots is None else cycle_plots
    save_model_ = cfg.SAVE_MODEL if save_model_ is None else save_model_
    grid_cycle = cfg.GRID_CYCLE if grid_cycle is None else grid_cycle
    grid_final = cfg.GRID_FINAL if grid_final is None else grid_final
    ansatze = cfg.ANSATZE if ansatze is None else ansatze
    validate(p)

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax
    import jax.numpy as jnp
    import numpy as np
    jax.config.update("jax_enable_x64", True)
    from bh_src import (ΨMLP, ΩMLP, IMLP, sample_pde_collocs, sample_far_collocs, sample_R_collocs, pretrain,
                        plot_collocs, plot_results, save_model, plot_ω, plot_I)
    from bh_src.sampling import sample_pde_collocs_para, sample_far_collocs_para, sample_R_collocs_para, sample_axis_points, sample_bc_points
    from bh_src.physics import total_loss_aux, pde_loss, far_loss, ZnajekR_loss

    t_start = time.time()
    conf, M = p["conf"], p["M"]
    a = p["a"] * M                                           # physical spin
    R_0, NU = p["r0"], p["nu"]
    eps_u, eps_mu = p["eps_u"], p["eps_mu"]
    DOMAIN = [(eps_u, 1.0 - eps_u), (eps_mu, 1.0 - eps_mu)]
    run_dir = pathlib.Path(out_dir) / (name or run_name(p, ansatze=ansatze))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "params.json").write_text(json.dumps({**{k: p[k] for k in PARAM_KEYS}, "_ansatze": ansatze}, indent=2, default=list))
    print(f"Run dir: {run_dir}")
    print("Parameters: " + ", ".join(f"{k}={p[k]}" for k in PARAM_KEYS) + f", ansatze={ansatze}", flush=True)

    def save_fig(fig, fname, **kw):
        fig.savefig(run_dir / fname, **kw)
        plt.close(fig)

    # 1. collocation points
    key = jax.random.PRNGKey(p["seed"])
    key, key_pts = jax.random.split(key)
    if conf == "PARA":
        k_pde, k_far, k_R = jax.random.split(key_pts, 3)
        uμ_pde = sample_pde_collocs_para(p["n_pde"], k_pde, R_0, NU, M, a, domain=DOMAIN)
        uμ_far = sample_far_collocs_para(p["n_far"], k_far, R_0, NU, M, a, ε_u=eps_u, ε_μ=eps_mu)
        uμ_R = sample_R_collocs_para(p["n_r"], k_R, R_0, NU, M, a, ε_u=eps_u, ε_μ=eps_mu)
    else:   # MONO keeps the plain rectangle
        uμ_pde = sample_pde_collocs(p["n_pde"], key_pts, domain=DOMAIN)
        uμ_far = sample_far_collocs(p["n_far"], key_pts, ε_u=eps_u, ε_μ=eps_mu)
        uμ_R = sample_R_collocs(p["n_r"], key_pts, ε_u=eps_u, ε_μ=eps_mu)
    if plots:
        fig, _ = plot_collocs(uμ_pde, M=M, a=a)
        save_fig(fig, "collocs.pdf")
    # BC point sets (used only when ansatze=False)
    key, k_axis, k_bc = jax.random.split(key, 3)
    uμ_axis = sample_axis_points(p["n_axis"], eps_u, eps_mu, M, a, k_axis)
    uμ_bc   = sample_bc_points(p["n_bc"],   eps_mu, R_0, NU, M, a, k_bc)
    # 2. networks
    key, k_psi, k_omega, k_i = jax.random.split(key, 4)
    Ψ_model = ΨMLP(in_dim=2, n_hidden=p["n_hidden"], num_layers=p["num_layers"], conf=conf, Ψ_0=1.0, r_0=R_0, ν=NU, M=M, a=a, ansatz=ansatze, key=k_psi)
    ω_model = ΩMLP(in_dim=1, n_hidden=p["n_hidden"], num_layers=p["num_layers"], M=M, a=a, ansatz=ansatze, key=k_omega)
    I_model = IMLP(in_dim=1, n_hidden=p["n_hidden"], num_layers=p["num_layers"], ansatz=ansatze, key=k_i)
    models = (Ψ_model, ω_model, I_model) 
    # 3. supervised pre-training
    pre_info, t_pre = {}, 0.0
    if p["n_pretrain"] > 0:
        t0 = time.time()
        uμ_pre = jnp.concatenate([uμ_pde, uμ_far])
        models, info = pretrain(models, uμ_pre, n_steps=p["n_pretrain"], lr=p["lr_pretrain"],
                                print_every=max(1, p["n_pretrain"] // 5))
        t_pre = time.time() - t0
        pre_info = {k: v for k, v in info.items() if k != "history"}
        print("\nPre-training summary:")
        for k_, v in pre_info.items():
            print(f"  {k_}: {v}")
    if plots:
        fig, _ = plot_results(models, M=M, a=a, domain=DOMAIN, n_grid=grid_cycle)
        save_fig(fig, "pretrain_result.pdf")
        fig, _ = plot_ω(models); save_fig(fig, "pretrain_omega.pdf")
        fig, _ = plot_I(models); save_fig(fig, "pretrain_I.pdf")

    # 4. alternating second-order cycles
    def on_cycle_end(cycle, models_):
        fig, _ = plot_results(models_, M=M, a=a, domain=DOMAIN, n_grid=grid_cycle)
        save_fig(fig, f"{p['method']}_cycle_{cycle:02d}_psi.pdf")

    t0 = time.time()
    models, rows = train_cycles_second_order(
        models, uμ_pde, uμ_far, uμ_R, uμ_axis, uμ_bc, M, a,
        phase_a=p["phase_a"], phase_b=p["phase_b"], n_cycles=p["n_cycles"],
        steps_a=p["steps_a"], steps_b=p["steps_b"], method=p["method"], rtol=p["rtol"], atol=p["atol"],
        lam_far=p["lambda_far"], lam_znajek=p["lambda_znajek"], lam_bc=p["lambda_bc"],
        on_cycle_end=on_cycle_end if (plots and cycle_plots) else None)
    t_train = time.time() - t0

    # 5. final losses (components evaluated on the training points)
    total, comps = total_loss_aux(models, uμ_pde, uμ_far, uμ_R, M, a, p["lambda_far"], p["lambda_znajek"],
                                  uμ_axis=uμ_axis, uμ_bc=uμ_bc, λ_bc=p["lambda_bc"])
    final = dict(pde=float(pde_loss(models, uμ_pde, M, a)), far=float(far_loss(models, uμ_far, M, a)),
                 znajek=float(ZnajekR_loss(models, uμ_R, M, a)), bc=float(comps[3]), total=float(total))

    # 6. figures + model
    if plots:
        if rows:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            x = np.arange(1, len(rows) + 1)
            ax.semilogy(x, [r[-1] for r in rows], color="k", lw=1.2)
            for xi, r in zip(x, rows):
                ax.plot(xi, r[-1], "o", color="C0" if r[1] == "A" else "C1")
            ax.plot([], [], "o", color="C0", label="after phase A"); ax.plot([], [], "o", color="C1", label="after phase B")
            ax.set_xlabel("phase #"); ax.set_ylabel("total loss"); ax.set_title(f"{p['method']} loss"); ax.legend()
            save_fig(fig, f"loss_{p['method']}.pdf")
        fig, _ = plot_results(models, M=M, a=a, domain=DOMAIN, n_grid=grid_final); save_fig(fig, "result.pdf")
        fig, _ = plot_ω(models); save_fig(fig, "omega.pdf")
        fig, _ = plot_I(models); save_fig(fig, "I.pdf")
    if save_model_:
        save_model(run_dir / "models.eqx", models)
        print(f"Saved models to {run_dir / 'models.eqx'}")

    results = dict(
        name=run_dir.name, status="ok",
        params={**{k: p[k] for k in PARAM_KEYS}, "ansatze": ansatze},
        final=final, pretrain=pre_info,
        history=[dict(cycle=r[0], phase=r[1], pde=r[2], far=r[3], znajek=r[4], bc=r[5], total=r[6]) for r in rows],
        time_s=dict(pretrain=t_pre, train=t_train, total=time.time() - t_start))
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, default=list))
    return results

class _Tee:
    def __init__(self, stream, fh): self.stream, self.fh = stream, fh
    def write(self, s): self.stream.write(s); self.fh.write(s); return len(s)
    def flush(self): self.stream.flush(); self.fh.flush()
    def __getattr__(self, k): return getattr(self.stream, k)

def main(argv=None) -> int:
    ns = build_parser().parse_args(argv)
    p = resolve_params(ns)
    validate(p)
    run_dir = pathlib.Path(ns.out_dir) / (ns.name or run_name(p, ansatze=ns.ansatze))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "log.txt", "w") as fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old_out, fh), _Tee(old_err, fh)
        try:
            run(p, out_dir=ns.out_dir, name=ns.name, plots=ns.plots, cycle_plots=ns.cycle_plots,
                save_model_=ns.save_model, grid_cycle=ns.grid_cycle, grid_final=ns.grid_final,
                ansatze=ns.ansatze)
        finally:
            sys.stdout, sys.stderr = old_out, old_err
    return 0

if __name__ == "__main__":
    sys.exit(main())
