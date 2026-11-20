"""
Training for GRFFEPINN
==================================
Driven by the loss ``total_loss`` from ``physics.py`` (PDE + far field).  Second-order fine-tuning with SSBFGS or SSBroyden:
self-scaled quasi-Newton methods (``ssbroyden_optimistix`` add-on, or an optimistix fork that provides ``AbstractSSBFGS``/``AbstractSSBroyden``).
They run inside an ``optx.minimise`` call that is JIT-compiled end-to-end.
"""
from __future__ import annotations
from collections.abc import Callable
from typing import Any
import jax
import equinox as eqx
import optimistix as optx
try:                                    # add-on package:  pip install ssbroyden-optimistix
  from ssbroyden_optimistix import AbstractSSBFGS, AbstractSSBroyden
  _ADDON = True
except ImportError:                     # fork that exposes the classes directly in `optimistix`
  AbstractSSBFGS, AbstractSSBroyden = optx.AbstractSSBFGS, optx.AbstractSSBroyden
  _ADDON = False
from .physics import total_loss
# =============================================================================
# Optimistix solver definitions — SSBFGS and SSBroyden
# =============================================================================
# Both solvers combine a self-scaled quasi-Newton update with a LinearTrustRegion search.  The two classes below just fix the "flavour" of quasi-Newton update.
def _no_verbose(**_: object) -> None:
  pass
# the add-on expects `verbose` to be a collection of strings (empty = silent); the fork expects a callable
_VERBOSE = frozenset() if _ADDON else _no_verbose

class _SSBFGSSolver(AbstractSSBFGS):
  """Self-Scaled BFGS + LinearTrustRegion. Exposed as method="ssbfgs"."""
  rtol:            float
  atol:            float
  norm:            Callable             = optx.max_norm
  use_inverse:     bool                 = True
  initial_scaling: Any                  = True
  alpha:           Any                  = 1e-4
  search:          optx.AbstractSearch  = optx.LinearTrustRegion()
  descent:         optx.AbstractDescent = optx.NewtonDescent()
  verbose:         Any                  = _VERBOSE

class _SSBroydenSolver(AbstractSSBroyden):
  """Self-Scaled Broyden + LinearTrustRegion. Exposed as method="ssbroyden"."""
  rtol:            float
  atol:            float
  norm:            Callable             = optx.max_norm
  use_inverse:     bool                 = True
  initial_scaling: Any                  = True
  alpha:           Any                  = 1e-4
  search:          optx.AbstractSearch  = optx.LinearTrustRegion()
  descent:         optx.AbstractDescent = optx.NewtonDescent()
  verbose:         Any                  = _VERBOSE
_SOLVER_REGISTRY: dict[str, type] = {"ssbfgs": _SSBFGSSolver, "ssbroyden": _SSBroydenSolver,}
def _make_solver(method: str, rtol: float, atol: float) -> optx.AbstractMinimiser:
  cls = _SOLVER_REGISTRY.get(method)
  if cls is None:
    raise ValueError(
      f"Unknown method '{method}'. "
      f"Supported: {sorted(_SOLVER_REGISTRY)}")
  # BestSoFarMinimiser guards against the solver walking away from the best iterate near convergence.
  return optx.BestSoFarMinimiser(cls(rtol=rtol, atol=atol))
# =============================================================================
def train_second_order(
    models: tuple[eqx.Module, eqx.Module, eqx.Module],
    uμ_pde: jax.Array,
    uμ_far: jax.Array,
    uμ_R: jax.Array,
    M: float,
    a: float,
    *,
    uμ_axis: jax.Array | None = None,
    uμ_bc: jax.Array | None = None,
    method: str = "ssbroyden",
    max_steps: int = 5000,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    λ_far: float = 1.0,
    λ_ZnajekR: float = 0.0,
    λ_bc: float = 1.0,
) -> tuple[tuple[eqx.Module, eqx.Module, eqx.Module], float]:
    """Second-order fine-tuning via `optimistix.minimise`."""
    params, static = eqx.partition(models, eqx.is_inexact_array)
    def _loss(params: Any, static_arg: Any) -> jax.Array:
      m = eqx.combine(params, static_arg)
      return total_loss(m, uμ_pde, uμ_far, uμ_R, M, a,
                        λ_far=λ_far, λ_ZnajekR=λ_ZnajekR,
                        uμ_axis=uμ_axis, uμ_bc=uμ_bc, λ_bc=λ_bc)
    solver = _make_solver(method=method, rtol=rtol, atol=atol)
    @eqx.filter_jit
    def _solve(p, s):
      return optx.minimise(_loss, solver, p, args=s, max_steps=max_steps, throw=False)
    sol = _solve(params, static)
    trained = eqx.combine(sol.value, static)
    final_loss = float(total_loss(trained, uμ_pde, uμ_far, uμ_R, M, a, λ_far=λ_far, λ_ZnajekR=λ_ZnajekR, uμ_axis=uμ_axis, uμ_bc=uμ_bc, λ_bc=λ_bc))
    return trained, final_loss