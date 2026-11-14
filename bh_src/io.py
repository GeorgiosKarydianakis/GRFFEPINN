"""
Save / load utilities for Equinox models
========================================
We use ``eqx.tree_serialise_leaves`` / ``eqx.tree_deserialise_leaves`` to write every JAX array in the model (weights, biases) to a binary ``.eqx`` file.
Loading requires a *structural template* — an instance of the same class with identical hyperparameters — whose array shapes must match the saved file.
Example
-------
  save_model("checkpoints/helmholtz.eqx", model)
  fresh  = HelmholtzMLP(n_hidden=64, num_layers=4, n_modes=10,  key=jax.random.PRNGKey(0))
  model  = load_model("checkpoints/helmholtz.eqx", like=fresh)
"""
from __future__ import annotations
from pathlib import Path
import equinox as eqx
def save_model(path: str | Path, model: eqx.Module) -> None:
  """Serialise every JAX array leaf of *model* to *path* (parent dir auto-created)."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, "wb") as f:
    eqx.tree_serialise_leaves(f, model)
def load_model(path: str | Path, like: eqx.Module) -> eqx.Module:
  """Restore a model from *path* into the structure of *like*.
  *like* must be an instance of the same class with matching hyperparameters (width, depth, number of Fourier modes, domain length).
  """
  with open(path, "rb") as f:
    return eqx.tree_deserialise_leaves(f, like)