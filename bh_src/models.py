"""
Models for GRFFEPINN
================================
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import equinox as eqx
from .physics import u_bound, r_from_u, r_BH
# ── Xavier-initialised Linear ────────────────────────────────────────────────
def _linear_xavier(
    fan_in: int, fan_out: int, *, key: jax.Array
) -> eqx.nn.Linear:
    # Xavier (Glorot) normal weights
    k_w, _ = jax.random.split(key)
    std = (2.0 / (fan_in + fan_out)) ** 0.5
    layer = eqx.nn.Linear(fan_in, fan_out, key=key)
    return eqx.tree_at(
        lambda l: l.weight,
        layer,
        jax.random.normal(k_w, layer.weight.shape) * std,)
# ── The network ──────────────────────────────────────────────────────────────
class ΨMLP(eqx.Module):
  layers: list
  Ψ_0: float
  r_0: float
  ν: float
  M: float
  a: float
  conf: str = eqx.field(static=True)
  ansatz: bool = eqx.field(static=True)
  def __init__(
    self,
    in_dim: int = 2,
    n_hidden: int = 64,
    num_layers: int = 4,
    conf: str = "PARA",
    Ψ_0: float = 1.0,
    r_0: float = 1e3,
    ν: float = 1.0,
    M: float = 1.0,
    a: float = 0.9,
    ansatz: bool = True,
    *,
    key: jax.Array,):
    if conf not in ("MONO", "PARA"):
      raise ValueError(f"conf must be 'MONO' or 'PARA', got {conf!r}")
    self.conf = conf
    self.ansatz = ansatz
    self.Ψ_0 = Ψ_0
    self.r_0 = float(r_0)
    self.ν = float(ν)
    self.M = float(M)
    self.a = float(a)
    dims = [in_dim] + [n_hidden] * num_layers + [1]
    keys = jax.random.split(key, len(dims) - 1)
    self.layers = [
      _linear_xavier(dims[i], dims[i + 1], key=keys[i])
      for i in range(len(dims) - 1)]
  def _prefactor(self, u, μ):
    """(1-μ) for MONO; envelope * (1-μ) for PARA."""
    if self.conf == "MONO":
      return 1.0 - μ
    envelope = ((r_from_u(u, self.M, self.a) + self.r_0) / (r_BH(self.M, self.a) + self.r_0)) ** self.ν
    return envelope * (1.0 - μ)
  def __call__(self, uμ: jax.Array) -> jax.Array:
    u, μ = uμ[0], uμ[1]
    h = uμ
    for layer in self.layers[:-1]:
      h = jnp.tanh(layer(h))
    raw = self.layers[-1](h).squeeze()
    if not self.ansatz:                           # plain MLP output
      return raw
    u_d = u - u_bound(μ, self.r_0, self.ν, self.M, self.a)
    return self._prefactor(u, μ) * (u_d * raw + self.Ψ_0)
  def seed(self, uμ: jax.Array) -> jax.Array:
    """Analytic target for pre-training: prefactor(u, μ) · Ψ_0.
    MONO: (1 − μ) · Ψ_0
    PARA: envelope(u, μ) · (1 − μ) · Ψ_0
    """
    return self._prefactor(uμ[0], uμ[1]) * self.Ψ_0
def _Ω_BH(M: float, a: float) -> float:
  r_H = M + jnp.sqrt(M**2 - a**2)
  return a / (r_H**2 + a**2)
class ΩMLP(eqx.Module):
  layers: list
  Ω_BH: float
  ansatz: bool = eqx.field(static=True)
  def __init__(
    self,
    in_dim: int = 1,
    n_hidden: int = 64,
    num_layers: int = 4,
    M: float = 1.0,
    a: float = 0.9,
    ansatz: bool = True,
    *,
    key: jax.Array,):
    self.Ω_BH = float(_Ω_BH(M, a))
    self.ansatz = ansatz
    dims = [in_dim] + [n_hidden] * num_layers + [1]
    keys = jax.random.split(key, len(dims) - 1)
    self.layers = [
        _linear_xavier(dims[i], dims[i + 1], key=keys[i])
        for i in range(len(dims) - 1)]
  def __call__(self, Ψ: jax.Array) -> jax.Array:
      """Ψ: scalar ή shape (1,) -> scalar 0.5 * Ω_BH (1 + Ψ * raw)."""
      h = jnp.atleast_1d(Ψ)
      for layer in self.layers[:-1]:
        h = jnp.tanh(layer(h))
      raw = self.layers[-1](h).squeeze()
      if not self.ansatz:  # plain MLP output
        return raw
      return 0.5 * self.Ω_BH * (1 + Ψ * raw)
class IMLP(eqx.Module):
  layers: list
  ansatz: bool = eqx.field(static=True) 
  def __init__(
    self,
    in_dim: int = 1,
    n_hidden: int = 64,
    num_layers: int = 4,
    ansatz: bool = True,
    *,
    key: jax.Array,):
      self.ansatz = ansatz
      dims = [in_dim] + [n_hidden] * num_layers + [1]
      keys = jax.random.split(key, len(dims) - 1)
      self.layers = [
          _linear_xavier(dims[i], dims[i + 1], key=keys[i])
          for i in range(len(dims) - 1)]
  def __call__(self, Ψ: jax.Array) -> jax.Array:
      """Ψ: scalar or shape (1,) -> scalar raw * Ψ."""
      h = jnp.atleast_1d(Ψ)
      for layer in self.layers[:-1]:
        h = jnp.tanh(layer(h))
      raw = self.layers[-1](h).squeeze()
      if not self.ansatz: # plain MLP output
        return raw
      return raw * jnp.squeeze(Ψ)