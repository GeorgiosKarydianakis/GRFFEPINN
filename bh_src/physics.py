"""
Physics for the BH magnetosphere problem
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import equinox as eqx
"""
------------------------------------PART 1: Paraboloidal (& Monopole) configurations ----------------------------------
====================================
Governing equation on [(0,1),(1,0)]:
    "{\frac{(1-u)^4}{r_H^2}Ψ_{,uu} + \frac{1-μ^2}{Δ}Ψ_{,μμ} + \frac{(1-u)^3}{r_H^2}\left[ (1-u)\left(\frac{A_{,u}}{A} - \frac{Σ_{,u}}{Σ}\right) - 2 \right]Ψ_{,u} \bigg\} \cdot \left[ 1 - \frac{2Mr_H}{Σ(1-u)} + \frac{4M a ω r_H (1-μ^2)}{Σ(1-u)} - \frac{ω^2 A (1-μ^2)}{Σ} \right]+ \frac{(1-u)^2}{r_H} \left[ \left( \\frac{2M}{Σ} - \frac{4Maω(1-μ^2)}{Σ} \right) \left( (1-u)\frac{A_{,u}}{A} - 1 \right) + \frac{(1-u)^2}{r_H}\left( \frac{Σ_{,u}}{Σ} - \frac{A_{,u}}{A} \right) \right] Ψ_{,u}+ \frac{1-μ^2}{ΔΣ} \left\{ ω A (ω - 2Ω) \left[ 2μ - (1-μ^2)\left(\frac{A_{,μ}}{A} - \frac{Σ_{,μ}}{Σ}\\right) \right] - 2ωΩϖ^2 Σ \frac{A_{,μ}}{A} - \frac{2Mr_H}{Σ(1-u)}Σ_{,μ} \right\} Ψ_{,μ}- \frac{ω' A (1-μ^2)}{Σ} (ω - Ω) \left[ \frac{(1-u)^4}{r_H^2}Ψ_{,u}^2 + \frac{1-μ^2}{Δ}Ψ_{,μ}^2 \right] = -\frac{4Σ}{Δ} I I'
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
# Metric-function derivatives obtained by automatic differentiation.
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
def total_loss(
  models: tuple[eqx.Module, eqx.Module, eqx.Module], uμ_pde: jax.Array, uμ_far: jax.Array, uμ_R: jax.Array, M: float, a: float, λ_far: float = 1.0, λ_ZnajekR: float = 0.0) -> jax.Array:
  loss_pde = pde_loss(models, uμ_pde, M, a)
  loss_far = far_loss(models, uμ_far, M, a)
  loss_ZnajekR = ZnajekR_loss(models, uμ_R, M, a)
  return loss_pde + λ_far * loss_far + λ_ZnajekR * loss_ZnajekR
def total_loss_aux(models, uμ_pde, uμ_far, uμ_R, M, a, λ_far: float = 1.0, λ_ZnajekR: float = 1.0):
  lp = pde_loss(models, uμ_pde, M, a)
  lf = far_loss(models, uμ_far, M, a)
  lR = ZnajekR_loss(models, uμ_R, M, a)
  total = lp + λ_far * lf + λ_ZnajekR * lR
  return total, jnp.stack([lp, lf, lR, total])   # aux: (3,) array
  """
  ------------------------------------PART 2: Vertical magnetic field --------------------------------------------------
\left[\frac{ϖ^2Ψ_{ϖϖ}+2ϖ zΨ_{ϖ z}+z^2Ψ_{zz}}{ϖ^2+z^2}+\frac{1}{Δ}\left(ϖ^2Ψ_{zz}-2ϖ zΨ_{ϖ z}+z^2Ψ_{ϖϖ}-ϖΨ_{ϖ}-zΨ_z\right)+\frac{ϖΨ_{ϖ}+zΨ_z}{\sqrt{ϖ^2+z^2}}\left(\frac{ϖ A_ϖ+zA_z}{A\sqrt{ϖ^2+z^2}}-\frac{ϖ Σ_ϖ+zΣ_z}{Σ\sqrt{ϖ^2+z^2}}\right)+\frac{ϖΨ_z-zΨ_ϖ}{Δ}\frac{z}{ϖ}\right]\cdot\left(1-\frac{2M\sqrt{ϖ^2+z^2}}{Σ}+\frac{4Maωϖ^2}{Σ(ϖ^2+z^2)}-\frac{ω^2Aϖ^2}{Σ\left(ϖ^2+z^2\right)}\right)+\left(\frac{2M}{Σ}-\frac{4Maωϖ^2}{Σ\left(ϖ^2+z^2\right)}\right)\left(\frac{A_r}{A}-\frac{1}{r}\right)\left(ϖΨ_ϖ+zΨ_z\right)+\left(\frac{Σ_r}{Σ}-\frac{A_r}{A}\right)\frac{ϖΨ_ϖ+zΨ_z}{\sqrt{ϖ^2+z^2}}-\left(2\frac{z}{ϖ}+\frac{A_θ}{A}-\frac{Σ_θ}{Σ}\right)ω A(ω-2Ω)\frac{ϖ^2}{\left(ϖ^2+z^2\right)ΔΣ}\left(zΨ_ϖ-ϖΨ_z\right)-2ωΩρ^2\frac{A_θ}{A}\frac{zΨ_ϖ-ϖΨ_z}{Δ}-2M\frac{Σ_θ}{ΔΣ^2}\sqrt{ϖ^2+z^2}\left(zΨ_ϖ-ϖΨ_z\right)-ω'\frac{A}{Σ}\frac{ϖ^2}{ϖ^2+z^2}(ω-Ω)\left[\left(ϖΨ_ϖ+zΨ_z\right)^2+\frac{\left(zΨ_ϖ-ϖΨ_z\right)^2}{Δ}\right]+\frac{4Σ}{Δ}II'=0
  """
  #####------- functions -------#####
def B_Psi(Ψ_model, ϖ, z):
  return Ψ_model(jnp.array([[ϖ, z]]))[0, 0]
def B_omega(Ψ_model, ω_model, ϖ, z):
  Ψ = B_Psi(Ψ_model, ϖ, μ)
  return ω_model(jnp.array([[Ψ]]))[0, 0]
def B_I(Ψ_model, I_model, ϖ, z):
  Ψ = _Psi(Ψ_model, ϖ, z)
  return I_model(jnp.array([[Ψ]]))[0, 0]
def BDelta(ϖ, z, M, a):
  r = jnp.sqrt(ϖ**2+z**2)
  return r**2 - 2.0 * M * r + a**2
def BSigma(ϖ, z, M, a):
  r = jnp.sqrt(ϖ**2+z**2)
  return r**2 + a**2 * (z/r)**2
def BA_func(ϖ, z, M, a):
  r = jnp.sqrt(ϖ**2+z**2)
  D = BDelta(ϖ, z, M, a)
  return (r**2 + a**2)**2 - a**2 * D * (ϖ/r)**2
def BΩ_ZAMO(u, z, M, a):
  r = jnp.sqrt(ϖ**2+z**2)
  A = BA_func(ϖ, z, M, a)
  return 2.0 * M * a * r / A
def Balpha_lapse(ϖ, z, M, a):
  D = BDelta(ϖ, z, M, a)
  S = BSigma(ϖ, z, M, a)
  A = BA_func(ϖ, z, M, a)
  return jnp.sqrt(D * S / A)
def varrho(ϖ, z, M, a):
  r=jnp.sqrt(ϖ**2+z**2)
  A = BA_func(ϖ, z, M, a)
  S = BSigma(ϖ, z, M, a)
  return jnp.sqrt(A / S) * jnp.sqrt(jnp.maximum(ϖ**2/r**2, 0.0))
def Bsingular_factor_Q(ϖ, z, ω, M, a):
  r = jnp.sqrt(ϖ**2+z**2)
  S = BSigma(ϖ, z, M, a)
  A = BA_func(ϖ, z, M, a)
  return (1.0 - 2.0 * M * r / S + 4.0 * M * a * ω * r * (ϖ/r)**2 / S - ω**2 * A * (ϖ/r)**2 / S)
#####-------PDE residual-------#####
def Bpde_residual(models: tuple[eqx.Module, eqx.Module, eqx.Module], ϖz: jax.Array, M: float, a: float) -> jax.Array:
  Ψ_model, ω_model, I_model = models
  r_H = r_BH(M, a)
  def eval_Ψ(ϖ, z):
    return jnp.squeeze(Ψ_model(jnp.array([ϖ, z])))
  def eval_ω(Ψ_val):
    return jnp.squeeze(ω_model(jnp.atleast_1d(Ψ_val)))
  def eval_I(Ψ_val):
    return jnp.squeeze(I_model(jnp.atleast_1d(Ψ_val)))
  def resid_fn(pt):
    ϖ, z = pt[0], pt[1]
    Ψ = eval_Ψ(ϖ, z)
    Ψ_ϖ = jax.grad(eval_Ψ, argnums=0)(ϖ, z)
    Ψ_ϖϖ = jax.grad(jax.grad(eval_Ψ, argnums=0), argnums=0)(ϖ, z)
    Ψ_z = jax.grad(eval_Ψ, argnums=1)(ϖ, z)
    Ψ_zz = jax.grad(jax.grad(eval_Ψ, argnums=1), argnums=1)(ϖ, z)
    Ψ_ϖz = jax.grad(jax.grad(eval_Ψ, argnums=0), argnums=1)(ϖ, z)
    ω = eval_ω(Ψ)
    I = eval_I(Ψ)
    ω_prime = jax.grad(eval_ω)(Ψ)
    I_prime = jax.grad(eval_I)(Ψ)
    Δ = BDelta(ϖ, z, M, a)
    Σ = BSigma(ϖ, z, M, a)
    A = BA_func(ϖ, z, M, a)
    Ω = BΩ_ZAMO(ϖ, z, M, a)
    ϱ = varrho(ϖ, z, M, a)
    r = jnp.sqrt(ϖ**2+z**2)
    A_ϖ = jax.grad(BA_func, argnums=0)(ϖ, z, M, a)
    A_z = jax.grad(BA_func, argnums=1)(ϖ, z, M, a)
    A_r = (ϖ * A_ϖ + z * A_z)/jnp.sqrt(ϖ**2+z**2)
    A_θ = z * A_ϖ - ϖ * A_z
    Σ_ϖ = jax.grad(BSigma, argnums=0)(ϖ, z, M, a)
    Σ_z = jax.grad(BSigma, argnums=1)(ϖ, z, M, a)
    Σ_r = (ϖ * Σ_ϖ + z * Σ_z)/jnp.sqrt(ϖ**2+z**2)
    Σ_θ = z * Σ_ϖ - ϖ * Σ_z
    Q = Bsingular_factor_Q(ϖ, z, ω, M, a)
    pde_r = (ϖ**2 * Ψ_ϖϖ + 2*ϖ*z*Ψ_ϖz + z**2 * Ψ_zz)/r**2 + (1/Δ) * (ϖ**2 * Ψ_zz -2*ϖ*z*Ψ_ϖz +z**2 *Ψ_ϖϖ-ϖ*Ψ_ϖz*Ψ_z) + \
    (ϖ * Ψ_ϖ + z * Ψ_z) * (A_r /A -Σ_r / Σ)/r - (z * Ψ_ϖ -ϖ * Ψ_z)*z/(Δ*ϖ) * (1 - 2 * M * r / Σ + 4 * M * a * ω * ϖ**2 / (Σ * r) - ω**2 * A * ϖ**2 / (Σ * r))\
    + (2 * M / Σ - 4 * M * a * ω * ϖ**2 / (Σ * r)) * (A_r / A - 1 / r) * (ϖ * Ψ_ϖ + z * Ψ_z) + (Σ_r / Σ - A_r / A) * (ϖ * Ψ_ϖ + z * Ψ_z)/r -\
    (2*z/ϖ + A_θ/A - Σ_θ/Σ) * ω * A * (ω-2*Ω) * (ϖ/r)**2 * (z * Ψ_ϖ - ϖ * Ψ_z)/(Δ*Σ) -2* ω * Ω * ϱ**2 * A_θ/A * (z * Ψ_ϖ - ϖ * Ψ_z) / Δ -\
    2 * M * Σ_θ * r / (Δ*Σ**2) * (z * Ψ_ϖ - ϖ * Ψ_z) - ω_prime * A * ϖ**2 / (Σ * r**2) * (ω - Ω) * ((ϖ*Ψ_ϖ+z*Ψ_z)**2 + (z*Ψ_ϖ-ϖ*Ψ_z)**2/Δ)+4*Σ*I*I_prime/Δ
    return pde_r
  return jax.vmap(resid_fn)(ϖz)
#####-------PDE loss-------#####
def Bpde_loss(models: tuple[eqx.Module, eqx.Module, eqx.Module], ϖz: jax.Array, M: float, a: float) -> jax.Array:
    r = Bpde_residual(models, ϖz, M, a)
    return jnp.mean(r ** 2)
#####-------Far-field------#####
def Bfar_loss(models: tuple[eqx.Module, eqx.Module, eqx.Module], ϖz_far: jax.Array, M: float, a: float, Ψ_0: float = 1.0) -> jax.Array:
  ϖ, z = pt[0], pt[1]
  Ψ_target = Ψ_0 * z**2
  psi_model, _, _ = models
  r_H = r_BH(M, a)
  def scalar_psi(ϖ, z):
    return jnp.squeeze(psi_model(jnp.array([ϖ, z])))
  def eval_r_deriv(pt):
    r = jnp.sqrt(ϖ**2+z**2)
    Ψ_ϖ = jax.grad(scalar_psi, argnums=0)(ϖ, z)
    Ψ_z = jax.grad(scalar_psi, argnums=1)(ϖ, z)
    return  (ϖ * Ψ_ϖ + z * Ψ_z) / r
  dPsi_dr = jax.vmap(eval_r_deriv)(ϖz_far)
  return jnp.mean(dPsi_dr ** 2)
def Btotal_loss(models: tuple[eqx.Module, eqx.Module, eqx.Module], ϖz_pde: jax.Array, ϖz_far: jax.Array, M: float, a: float, λ_far: float = 1.0,) -> jax.Array:
  loss_pde = Bpde_loss(models, ϖz_pde, M, a)
  loss_far = Bfar_loss(models, ϖz_far, M, a)
  return loss_pde + λ_far * loss_far
def Btotal_loss_aux(models, ϖz_pde, ϖz_far, M, a, λ_far: float = 1.0):
  lp = Bpde_loss(models, ϖz_pde, M, a)
  lf = Bfar_loss(models, ϖz_far, M, a)
  total = lp + λ_far * lf
  return total, jnp.stack([lp, lf, total])