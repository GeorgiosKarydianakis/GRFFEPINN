"""
Collocation-point sampling for GRFFEPINN
====================================================
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
from .physics import u_bound, r_BH
ε_u = 1e-3; ε_μ = 1e-3
def sample_pde_collocs(
  n_samples: int,
  key: jax.Array,
  domain: tuple[tuple[float, float], ...] = ((ε_u, 1.0 - ε_u), (ε_μ, 1.0 - ε_μ)),) -> jax.Array:
  """Uniform random points
  Parameters
  ----------
  n_samples : number of collocation points.
  key       : JAX PRNG key.
  domain    : range in u, range in μ
  Returns
  -------
  (n_samples, 2) float array of [u, μ] pairs.
  """
  (u_0, u_f), (μ_0, μ_f) = domain
  k1, k2 = jax.random.split(key)
  u_pts = jax.random.uniform(k1, shape=(n_samples, 1), minval=u_0, maxval=u_f)
  μ_pts = jax.random.uniform(k2, shape=(n_samples, 1), minval=μ_0, maxval=μ_f)
  return jnp.concatenate([u_pts, μ_pts], axis=1)
def sample_far_collocs(
  n_samples: int,
  key: jax.Array,
  ε_u: float = 1e-3,
  ε_μ: float = 1e-3,) -> jax.Array:
  """Sample points along the far-field boundary at u = 1.0 - 5ε_u with μ in [ε_μ, 1.0 - ε_μ]."""
  u_val = 1.0 - 5 * ε_u
  u_pts = jnp.full((n_samples, 1), u_val)
  μ_pts = jax.random.uniform(key, shape=(n_samples, 1), minval=ε_μ, maxval=1.0 - ε_μ)
  return jnp.concatenate([u_pts, μ_pts], axis=1)
def sample_R_collocs(
  n_samples: int,
  key: jax.Array,
  ε_u: float = 1e-3,
  ε_μ: float = 1e-3,) -> jax.Array:
  """Sample points along the Event Horizon surface (u=ε_u/20, μ in [ε_μ, 1.0- ε_μ])"""
  u_val = 0.05 * ε_u
  u_pts = jnp.full((n_samples, 1), u_val)
  μ_pts = jax.random.uniform(key, shape=(n_samples, 1), minval=ε_μ, maxval=1.0 - ε_μ)
  return jnp.concatenate([u_pts, μ_pts], axis=1)
# ── Paraboloidal configuration: only points inside the last flux surface (Ψ <= Ψ_0) ──────────
def sample_pde_collocs_para(
    n_samples: int,
    key: jax.Array,
    r_0: float,
    ν: float,
    M: float,
    a: float,
    domain: tuple[tuple[float, float], ...] = ((ε_u, 1.0 - ε_u), (ε_μ, 1.0 - ε_μ)),
    batch_factor: int = 2,
    max_iter: int = 100,) -> jax.Array:
    """Uniform in (u, μ) over the part of the rectangle with u <= u_bound(μ), i.e. between the axis and the last flux surface, where Ψ <= Ψ_0.  Rejection sampling: same density as ``sample_pde_collocs``, restricted to the valid region.  Returns (n_samples, 2)."""
    (u_0, u_f), (μ_0, μ_f) = domain
    kept, n_have = [], 0
    for _ in range(max_iter):
        key, k1, k2 = jax.random.split(key, 3)
        m = batch_factor * n_samples
        u = jax.random.uniform(k1, (m,), minval=u_0, maxval=u_f)
        μ = jax.random.uniform(k2, (m,), minval=μ_0, maxval=μ_f)
        ok = u <= u_bound(μ, r_0, ν, M, a)
        kept.append(jnp.stack([u[ok], μ[ok]], axis=1))
        n_have += int(ok.sum())
        if n_have >= n_samples:
          break
    else:
      raise RuntimeError("could not draw enough points inside the last flux surface; check r_0, ν, domain")
    return jnp.concatenate(kept)[:n_samples]
def μ_far_min(u_far: float, r_0: float, ν: float, M: float, a: float) -> float:
  """Smallest μ for which the last flux surface reaches u = u_far (closed-form inverse of u_bound)."""
  c = r_0 / (r_BH(M, a) + r_0)
  s = (1.0 - u_far) / (1.0 - c * u_far)
  return 1.0 - s ** ν
def sample_far_collocs_para(
  n_samples: int,
  key: jax.Array,
  r_0: float,
  ν: float,
  M: float,
  a: float,
  ε_u: float = ε_u,
  ε_μ: float = ε_μ,) -> jax.Array:
  """Far-field points on u = 1 - ε_u, only for the μ range where that arc lies inside the last flux surface (elsewhere the domain boundary is the flux surface, where Ψ = Ψ_0 is built in)."""
  u_far = 1.0 - ε_u
  μ_lo = max(ε_μ, float(μ_far_min(u_far, r_0, ν, M, a)))
  μ_pts = jax.random.uniform(key, shape=(n_samples, 1), minval=μ_lo, maxval=1.0 - ε_μ)
  return jnp.concatenate([jnp.full((n_samples, 1), u_far), μ_pts], axis=1)
def sample_R_collocs_para(
  n_samples: int,
  key: jax.Array,
  r_0: float,
  ν: float,
  M: float,
  a: float,
  ε_u: float = ε_u,
  ε_μ: float = ε_μ,) -> jax.Array:
  """Event Horizon collocation points on u = ε_u/20, only for the μ range where that arc lies inside the last flux surface."""
  u_R = 0.05 * ε_u
  μ_lo = max(ε_μ, float(μ_far_min(u_R, r_0, ν, M, a)))
  μ_pts = jax.random.uniform(key, shape=(n_samples, 1), minval=μ_lo, maxval=1.0 - ε_μ)
  return jnp.concatenate([jnp.full((n_samples, 1), u_R), μ_pts], axis=1)
def sample_axis_points(n_axis, ε_u, ε_μ, M, a, key):
    """Points at μ = 1 − eps_mu, u ∈ (u_min, u_max)."""
    u_lo = ε_u
    u_hi = 1.0 - ε_u
    u = jax.random.uniform(key, (n_axis,), minval=u_lo, maxval=u_hi)
    μ = jnp.full((n_axis,), 1.0 - ε_μ)
    return jnp.stack([u, μ], axis=-1)
def sample_bc_points(n_bc, ε_μ, r_0, ν, M, a, key):
    """Points on the curve u = u_bound(μ), μ ∈ (ε_μ, 1 − ε_μ)."""
    μ = jax.random.uniform(key, (n_bc,), minval=ε_μ, maxval=1.0 - ε_μ)
    u = jax.vmap(lambda m: u_bound(m, r_0, ν, M, a))(μ)
    return jnp.stack([u, μ], axis=-1)