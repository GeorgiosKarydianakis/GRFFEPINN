"""
Physics for GRFFEPINN
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import equinox as eqx
"""
====================================
Governing equation on [(0,1),(1,0)]:
  { ((1 - u)⁴ / r_H²) Ψ_{,uu} + ((1 - μ²) / Δ) Ψ_{,μμ} + ((1 - u)³ / r_H²) * [ (1 - u) * (A_{,u} / A - Σ_{,u} / Σ) - 2 ] Ψ_{,u} } * [ 1 - (2Mr_H) / (Σ(1 - u)) + (4M a ω r_H (1 - μ²)) / (Σ(1 - u)) - (ω² A (1 - μ²)) / Σ ] + ((1 - u)² / r_H) * [ ( 2M / Σ - (4Maω(1 - μ²)) / Σ ) * ( (1 - u) * (A_{,u} / A) - 1 ) + ((1 - u)² / r_H) * ( Σ_{,u} / Σ - A_{,u} / A ) ] Ψ_{,u} + ((1 - μ²) / (ΔΣ)) * { ω A (ω - 2Ω) * [ 2μ - (1 - μ²) * ( A_{,μ} / A - Σ_{,μ} / Σ ) ] - 2ωΩϖ² Σ (A_{,μ} / A) + ((2Mr_H) / (Σ(1 - u))) Σ_{,μ} } Ψ_{,μ} - ((ω' A (1 - μ²)) / Σ) (ω - Ω) * [ ((1 - u)⁴ / r_H²) Ψ_{,u}² + ((1 - μ²) / Δ) Ψ_{,μ}² ] = -(4Σ / Δ) I I'
"""
#####------- functions -------#####
def _Psi(Ψ_model, u, μ):
  return Ψ_model(jnp.array([[u, μ]]))[0, 0]
def _omega(Ψ_model, ω_model, u, μ):
  Ψ = _Psi(Ψ_model, u, μ)
  return ω_model(jnp.array([[Ψ]]))[0, 0]
def _I(Ψ_model, I_model, u, μ):
  Ψ = _Psi(Ψ_model, u, μ)
  return I_model(jnp.array([[Ψ]]))[0, 0]
def r_BH(M, a):
  return M + jnp.sqrt(M**2 - a**2)
def u_from_r(r, M, a):
  r_h = r_BH(M, a)
  return (r - r_h) / r
def r_from_u(u, M, a):
  r_h = r_BH(M, a)
  return r_h / (1.0 - u)
def u_min_from_epsilon(ε_u, M, a):
  r_h = r_BH(M, a)
  return ε_u / (r_h + ε_u)
def u_max_from_epsilon(ε_u):
  return 1.0 - ε_u
def Ω_BH(M, a):
  r_h = r_BH(M, a)
  return a / (r_h**2 + a**2)
def Delta(u, μ, M, a):
  r = r_from_u(u, M, a)
  return r**2 - 2.0 * M * r + a**2
def Sigma(u, μ, M, a):
  r = r_from_u(u, M, a)
  return r**2 + a**2 * μ**2
def A_func(u, μ, M, a):
  r = r_from_u(u, M, a)
  D = Delta(u, μ, M, a)
  return (r**2 + a**2)**2 - a**2 * D * (1.0 - μ**2)
def Ω_ZAMO(u, μ, M, a):
  r = r_from_u(u, M, a)
  A = A_func(u, μ, M, a)
  return 2.0 * M * a * r / A
def alpha_lapse(u, μ, M, a):
  D = Delta(u, μ, M, a)
  S = Sigma(u, μ, M, a)
  A = A_func(u, μ, M, a)
  return jnp.sqrt(D * S / A)
def varpi(u, μ, M, a):
  A = A_func(u, μ, M, a)
  S = Sigma(u, μ, M, a)
  return jnp.sqrt(A / S) * jnp.sqrt(jnp.maximum(1.0 - μ**2, 0.0))
def varpi_sq(u, μ, M, a):
  A = A_func(u, μ, M, a)
  S = Sigma(u, μ, M, a)
  return A / S * (1.0 - μ**2)
def singular_factor_Q(u, μ, ω, M, a):
  r = r_from_u(u, M, a)
  S = Sigma(u, μ, M, a)
  A = A_func(u, μ, M, a)
  s2 = 1.0 - μ**2
  return (1.0 - 2.0 * M * r / S + 4.0 * M * a * ω * r * s2 / S - ω**2 * A * s2 / S)
def R_conf(u,M,a):  #For plotting in conformal coordinates
  r = r_from_u(u,M,a)
  a_tld = a / M
  r_tld = r /M
  R = 1/2 * (r_tld - 1 + jnp.sqrt(r_tld**2 - 2 * r_tld + a_tld**2))
  return R
def u_bound(μ, r_0, ν, M, a):
  """Inner u boundary of the paraboloidal domain (the last flux surface). The last flux surface r (1 - μ^{1/ν}) = r_0 in spherical coordinates maps to this u = (r - r_h) / r under r = r_h / (1 - u).  The monopole problem re-uses the same domain with a large r_0.
  """
  s = jnp.pow(1.0 - μ, 1.0 / ν)
  r_h = r_BH(M, a)
  return (1.0 - s) / (1.0 - r_0 / (r_h + r_0) * s)
#####-------PDE residual-------#####
def pde_residual(models: tuple[eqx.Module, eqx.Module, eqx.Module], uμ: jax.Array, M: float, a: float) -> jax.Array:
  Ψ_model, ω_model, I_model = models
  r_H = r_BH(M, a)
  def eval_Ψ(u, μ):
    return jnp.squeeze(Ψ_model(jnp.array([u, μ])))
  def eval_ω(Ψ_val):
    return jnp.squeeze(ω_model(jnp.atleast_1d(Ψ_val)))
  def eval_I(Ψ_val):
    return jnp.squeeze(I_model(jnp.atleast_1d(Ψ_val)))
  def resid_fn(pt):
    u, μ = pt[0], pt[1]
    Ψ = eval_Ψ(u, μ)
    Ψ_u = jax.grad(eval_Ψ, argnums=0)(u, μ)
    Ψ_uu = jax.grad(jax.grad(eval_Ψ, argnums=0), argnums=0)(u, μ)
    Ψ_μ = jax.grad(eval_Ψ, argnums=1)(u, μ)
    Ψ_μμ = jax.grad(jax.grad(eval_Ψ, argnums=1), argnums=1)(u, μ)
    ω = eval_ω(Ψ)
    I = eval_I(Ψ)
    ω_prime = jax.grad(eval_ω)(Ψ)
    I_prime = jax.grad(eval_I)(Ψ)
    Δ = Delta(u, μ, M, a)
    Σ = Sigma(u, μ, M, a)
    A = A_func(u, μ, M, a)
    Ω = Ω_ZAMO(u, μ, M, a)
    ϖ = varpi(u, μ, M, a)
    A_u = jax.grad(A_func, argnums=0)(u, μ, M, a)
    A_μ = jax.grad(A_func, argnums=1)(u, μ, M, a)
    Σ_u = jax.grad(Sigma, argnums=0)(u, μ, M, a)
    Σ_μ = jax.grad(Sigma, argnums=1)(u, μ, M, a)
    Q = singular_factor_Q(u, μ, ω, M, a)
    pde_r = ((1.0 - μ) * (((1.0 - u)**4 / r_H**2) * Ψ_uu + ((1.0 - μ**2) / Δ) * Ψ_μμ + ((1.0 - u)**3 / r_H**2) * ((1.0 - u) * (A_u / A - Σ_u / Σ) - 2.0) * Ψ_u) * Q + (1.0 - μ) * ((1.0 - u)**2 / r_H) * (((2.0 * M) / Σ - (4.0 * M * a * ω * (1.0 - μ**2)) / Σ) * ((1.0 - u) * A_u / A - 1.0) + ((1.0 - u)**2 / r_H) * (Σ_u / Σ - A_u / A)) * Ψ_u + ((1.0 - μ) * (1.0 - μ**2) / (Σ * Δ)) * (ω * A * (ω - 2.0 * Ω) * (2.0 * μ - (1.0 - μ**2) * (A_μ / A - Σ_μ / Σ)) - 2.0 * ω * Ω * ϖ**2 * Σ * (A_μ / A) + ((2.0 * M * r_H) / (Σ * (1.0 - u))) * Σ_μ) * Ψ_μ - ((1.0 - μ) * ω_prime * A * (1.0 - μ**2) / Σ) * (ω - Ω) * (((1.0 - u)**4 / r_H**2) * Ψ_u**2 + ((1.0 - μ**2) / Δ) * Ψ_μ**2) + 4.0 * (1.0 - μ) * Σ * I * I_prime / Δ)
    return pde_r
  return jax.vmap(resid_fn)(uμ)
#####-------PDE loss-------#####
def pde_loss(models: tuple[eqx.Module, eqx.Module, eqx.Module], uμ: jax.Array, M: float, a: float) -> jax.Array:
    r = pde_residual(models, uμ, M, a)
    return jnp.mean(r ** 2)
#####-------Far-field------#####
def far_loss(models: tuple[eqx.Module, eqx.Module, eqx.Module], uμ_far: jax.Array, M: float, a: float) -> jax.Array:
  psi_model, _, _ = models
  r_H = r_BH(M, a)
  def scalar_psi(u, μ):
    return jnp.squeeze(psi_model(jnp.array([u, μ])))
  def eval_r_deriv(pt):
      u, μ = pt[0], pt[1]
      # Ψ_r = ((1-u)^2 / r_H) * Ψ_u : Neumann condition in r, not in the compactified u
      return ((1.0-u)**1 / r_H) * jax.grad(scalar_psi, argnums=0)(u, μ)
  dPsi_dr = jax.vmap(eval_r_deriv)(uμ_far)
  return jnp.mean(dPsi_dr ** 2)
#####-------Znajek------#####
def ZnajekR_residual(models: tuple[eqx.Module, eqx.Module, eqx.Module], uμ: jax.Array, M: float, a: float) -> jax.Array:
  Ψ_model, ω_model, I_model = models
  r_H = r_BH(M, a)
  def eval_Ψ(u, μ):
    return jnp.squeeze(Ψ_model(jnp.array([u, μ])))
  def eval_ω(Ψ_val):
    return jnp.squeeze(ω_model(jnp.atleast_1d(Ψ_val)))
  def eval_I(Ψ_val):
    return jnp.squeeze(I_model(jnp.atleast_1d(Ψ_val)))
  def resid_fn(pt):
    u, μ = pt[0], pt[1]
    Ψ = eval_Ψ(u, μ)
    Ψ_μ = jax.grad(eval_Ψ, argnums=1)(u, μ)
    ω = eval_ω(Ψ)
    I = eval_I(Ψ)
    Σ = Sigma(u, μ, M, a)
    A = A_func(u, μ, M, a)
    return I + 0.5 * (Ω_BH(M,a) - ω)*jnp.sqrt(A)/Σ * (μ**2 - 1)*Ψ_μ
  return jax.vmap(resid_fn)(uμ)
def ZnajekR_loss(models: tuple[eqx.Module, eqx.Module, eqx.Module], uμ_R: jax.Array, M: float, a: float) -> jax.Array:
  return jnp.mean(ZnajekR_residual(models, uμ_R, M, a)**2)
#####------- Soft boundary conditions (used when ansatz=False)-------#####
def axis_bc_loss(models, uμ_axis: jax.Array, M: float, a: float) -> jax.Array:
  """Ψ = 0 on the axis (μ = 1)."""
  psi_model = models[0]
  def scalar_psi(pt):
    return jnp.squeeze(psi_model(jnp.array([pt[0], pt[1]])))
  Ψ = jax.vmap(scalar_psi)(uμ_axis)
  return jnp.mean(Ψ ** 2)
def far_dirichlet_loss(models, uμ_bc: jax.Array, M: float, a: float) -> jax.Array:
  """Ψ(u_bound(μ), μ) = Ψ_0."""
  psi_model = models[0]
  def scalar_psi(pt):
    return jnp.squeeze(psi_model(jnp.array([pt[0], pt[1]])))
  Ψ = jax.vmap(scalar_psi)(uμ_bc)
  return jnp.mean((Ψ - psi_model.Ψ_0) ** 2)
def omega_bc_loss(models, M: float, a: float) -> jax.Array:
  """Ω(Ψ=0) = Ω_BH/2."""
  omega_model = models[1]
  ω0 = jnp.squeeze(omega_model(jnp.zeros(1)))
  return (ω0 - 0.5 * Ω_BH(M, a)) ** 2
def I_bc_loss(models) -> jax.Array:
  """I(Ψ=0) = 0."""
  I_model = models[2]
  I0 = jnp.squeeze(I_model(jnp.zeros(1)))
  return I0 ** 2
def total_loss(
  models, uμ_pde, uμ_far, uμ_R, M, a,
  λ_far: float = 1.0, λ_ZnajekR: float = 0.0,
  uμ_axis: jax.Array | None = None, uμ_bc: jax.Array | None = None,
  λ_bc: float = 1.0,
) -> jax.Array:
  loss = (pde_loss(models, uμ_pde, M, a)
          + λ_far * far_loss(models, uμ_far, M, a)
          + λ_ZnajekR * ZnajekR_loss(models, uμ_R, M, a))
  if not models[0].ansatz and uμ_axis is not None and uμ_bc is not None:
    loss = loss + λ_bc * (
        axis_bc_loss(models, uμ_axis, M, a)
        + far_dirichlet_loss(models, uμ_bc, M, a)
        + omega_bc_loss(models, M, a)
        + I_bc_loss(models))
  return loss
def total_loss_aux(
  models, uμ_pde, uμ_far, uμ_R, M, a,
  λ_far: float = 1.0, λ_ZnajekR: float = 0.0,
  uμ_axis: jax.Array | None = None, uμ_bc: jax.Array | None = None,
  λ_bc: float = 1.0,
):
  lp  = pde_loss(models, uμ_pde, M, a)
  lf  = far_loss(models, uμ_far, M, a)
  lR  = ZnajekR_loss(models, uμ_R, M, a)
  if not models[0].ansatz and uμ_axis is not None and uμ_bc is not None:
    lbc = (axis_bc_loss(models, uμ_axis, M, a)
           + far_dirichlet_loss(models, uμ_bc, M, a)
           + omega_bc_loss(models, M, a)
           + I_bc_loss(models))
  else:
    lbc = jnp.asarray(0.0)
  total = lp + λ_far * lf + λ_ZnajekR * lR + λ_bc * lbc
  return total, jnp.stack([lp, lf, lR, lbc, total])   # aux: (5,)