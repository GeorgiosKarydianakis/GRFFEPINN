"""
`edu_src` layout
------
    physics.py     — PDE residual, forcing, exact solution
    models.py      — Xavier init, Fourier feature transform, HelmholtzMLP
    sampling.py    — uniform random collocation points in the domain
    pretrain.py    — supervised pre-training: Ψ→Ψ_0(1-μ), ω→0.5Ω_BH, I→-0.25Ψ(2-Ψ)
    training.py    — SSBFGS / SSBroyden
    plot_utils.py  — collocation scatter + (exact | prediction | error) figure
    io.py          — save / load an Equinox model
    utils.py       — misc helpers
"""
__version__ = "0.1.0"
from .models import (ΨMLP, ΩMLP, IMLP)
from .physics import (pde_residual, pde_loss, far_loss, ZnajekR_loss, total_loss, total_loss_aux)
from .sampling import (sample_pde_collocs, sample_far_collocs, sample_R_collocs)
from .pretrain import (pretrain,)
from .training import (train_second_order,)
from .plot_utils import (plot_collocs, plot_results, plot_loss, plot_ω, plot_I)
from .io import (save_model, load_model,)
__all__ = [
    # models
    "ΨMLP", "ΩMLP", "IMLP",
    # physics
    "pde_residual", "pde_loss", "far_loss", "ZnajekR_loss", "total_loss", "total_loss_aux",
    # sampling
    "sample_pde_collocs", "sample_far_collocs", "sample_R_collocs",
    # training
    "pretrain", "train_second_order", "train",
    # plotting
    "plot_collocs", "plot_results", "plot_loss", "plot_ω", "plot_I",
    # io
    "save_model", "load_model",
]
