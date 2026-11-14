#Miscellaneous helpers
from __future__ import annotations
import jax
def make_key(seed: int = 0) -> jax.Array: #One-liner alias for ``jax.random.PRNGKey``— reads nicely in notebooks
  return jax.random.PRNGKey(seed)