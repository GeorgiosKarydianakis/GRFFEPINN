"""
Supervised pre-training for the BH magnetosphere PINN
=====================================================
Before the PDE-driven training in ``training.py``, put the three networks on the split-monopole-like profile by plain regression:
    Ψ(u, μ) -> Ψ_0 (1 - μ)                (fit on (u, μ) points)
    ω(Ψ)    -> 0.5 Ω_BH                    (fit on a 1-D grid of Ψ in [0, Ψ_0])
    I(Ψ)    -> -0.25 Ω_BH Ψ (2 - Ψ)       (fit on the same 1-D grid)
With Ψ_0 = 1 the Ψ target is exactly ``1 - μ`` and, evaluated on the Ψ = 1 - μ surface, the I target is ``-0.25 Ω_BH (1 - μ²)``
-----
* ω and I are functions of Ψ only, so they are fitted on a 1-D Ψ grid instead of on the Ψ the network currently predicts.  This keeps the three fits independent of each other (they share no parameters, so one joint Adam run is the same as three separate ones).
* The architectures already contain the target as a special case (the raw network output being 0), so the fit converges quickly and the pre-trained state is a clean starting point for ``train``.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import optax
# ── Targets ──────────────────────────────────────────────────────────────────
def Ψ_target(uμ: jax.Array, Ψ_0: float = 1.0) -> jax.Array:
  """(N, 2) points -> (N,) target Ψ_0 (1 - μ)."""
  return Ψ_0 * (1.0 - uμ[:, 1])
def ω_target(Ψ: jax.Array, Ω_BH: float) -> jax.Array:
  """(N,) Ψ values -> (N,) target 0.5 Ω_BH (constant)."""
  return jnp.full_like(Ψ, 0.5 * Ω_BH)
def I_target(Ψ: jax.Array, Ω_BH: float) -> jax.Array:
  """(N,) Ψ values -> (N,) target -0.25 Ω_BH Ψ (2 - Ψ)."""
  return -0.25 * Ω_BH * Ψ * (2.0 - Ψ)
# ── Loss ─────────────────────────────────────────────────────────────────────
def pretrain_loss_aux(models, uμ, ψ_grid, Ω_BH, Ψ_0, w_Ψ=1.0, w_ω=1.0, w_I=1.0):
  """Weighted sum of three MSE terms.  Returns (total, [l_Ψ, l_ω, l_I, total])."""
  Ψ_model, ω_model, I_model = models
  l_Ψ = l_Ψ = jnp.mean((jax.vmap(Ψ_model)(uμ) - jax.vmap(Ψ_model.seed)(uμ)) ** 2)
  l_ω = jnp.mean((jax.vmap(ω_model)(ψ_grid) - ω_target(ψ_grid, Ω_BH)) ** 2)
  l_I = jnp.mean((jax.vmap(I_model)(ψ_grid) - I_target(ψ_grid, Ω_BH)) ** 2)
  total = w_Ψ * l_Ψ + w_ω * l_ω + w_I * l_I
  return total, jnp.stack([l_Ψ, l_ω, l_I, total])
# ── Driver ───────────────────────────────────────────────────────────────────
def pretrain(
    models: tuple[eqx.Module, eqx.Module, eqx.Module],
    uμ: jax.Array,
    *,
    n_steps: int = 3000,
    lr: float = 1e-3,
    n_ψ: int = 512,
    Ω_BH: float | None = None,
    w_Ψ: float = 1.0,
    w_ω: float = 1.0,
    w_I: float = 1.0,
    print_every: int = 500,
) -> tuple[tuple[eqx.Module, eqx.Module, eqx.Module], dict]:
  """Supervised Adam pre-training of (Ψ, ω, I) onto the targets above.
  Parameters
  ----------
  models   : (Ψ_model, ω_model, I_model).
  uμ       : (N, 2) points where Ψ is fitted (e.g. PDE + far-field collocs).
  n_steps  : Adam steps.      lr : Adam learning rate.
  n_ψ      : size of the 1-D Ψ grid on which ω(Ψ) and I(Ψ) are fitted.
  w_*      : per-term loss weights.
  Returns
  -------
  (models, info) where info has the final per-term losses, max-abs errors,
  and ``history`` of shape (n_steps, 4) with columns [Ψ, ω, I, total].
  """
  Ψ_model, ω_model, I_model = models
  Ω_BH = float(ω_model.Ω_BH)
  Ψ_0 = float(Ψ_model.Ψ_0)
  ψ_grid = jnp.linspace(0.0, Ψ_0, n_ψ)
  optimizer = optax.adam(lr)
  params, static = eqx.partition(models, eqx.is_inexact_array)
  opt_state = optimizer.init(params)
  def _step(carry, _):
    params, opt_state = carry
    m = eqx.combine(params, static)
    (_, comps), grads = eqx.filter_value_and_grad(pretrain_loss_aux, has_aux=True)(
        m, uμ, ψ_grid, Ω_BH, Ψ_0, w_Ψ, w_ω, w_I)
    grads = eqx.filter(grads, eqx.is_inexact_array)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = eqx.apply_updates(params, updates)
    return (params, opt_state), comps
  @eqx.filter_jit
  def _run(params, opt_state, length):  # `length` is a Python int -> static
    (params, opt_state), hist = jax.lax.scan(_step, (params, opt_state), None, length=length)
    return params, opt_state, hist
  chunk = print_every if print_every else n_steps
  hist_chunks, done = [], 0
  while done < n_steps:
    k = min(chunk, n_steps - done)
    params, opt_state, h = _run(params, opt_state, k)
    hist_chunks.append(h)
    done += k
    if print_every:
      l = np.asarray(h[-1])
      print(f"  Pretrain {done:6d}/{n_steps}   Ψ = {l[0]:.3e}   ω = {l[1]:.3e}   I = {l[2]:.3e}")
  models = eqx.combine(params, static)
  history = np.asarray(jnp.concatenate(hist_chunks))
  # Max-abs errors of the final fit (easier to read than MSE)
  Ψ_m, ω_m, I_m = models
  err_Ψ = float(jnp.max(jnp.abs(jax.vmap(Ψ_m)(uμ) - jax.vmap(Ψ_m.seed)(uμ))))
  err_ω = float(jnp.max(jnp.abs(jax.vmap(ω_m)(ψ_grid) - ω_target(ψ_grid, Ω_BH))))
  err_I = float(jnp.max(jnp.abs(jax.vmap(I_m)(ψ_grid) - I_target(ψ_grid, Ω_BH))))
  info = {
      "pretrain_final_loss_Ψ": float(history[-1, 0]),
      "pretrain_final_loss_ω": float(history[-1, 1]),
      "pretrain_final_loss_I": float(history[-1, 2]),
      "pretrain_max_err_Ψ": err_Ψ,
      "pretrain_max_err_ω": err_ω,
      "pretrain_max_err_I": err_I,
      "n_pretrain": n_steps,
      "history": history,
  }
  return models, info