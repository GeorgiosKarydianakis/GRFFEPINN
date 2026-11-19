def plot_results(
    models, M, a,
    domain=((0.0, 1.0), (0.0, 1.0)),
    n_grid: int = 300, n_contours: int = 15,
    x_max: float = 5.0, z_max: float = 5.0,
    figsize=None, mask_outside: bool = True,
    mesh: str = "psi_both", residual_signed: bool = False,
    cmap=None, res_chunk: int = 8192,
    lines_on_residual: bool = False, conformal: bool = True,
):
    """mesh="both": ONE figure showing the whole upper hemisphere, x in [-x_max, x_max].
    LEFT half (x < 0) = PDE-residual mesh, RIGHT half (x > 0) = Ψ mesh + Ψ contour lines.
    ...
    When conformal=True the evaluation grid is *spherical*: R_BL is sampled linearly from r_H to
    sqrt(x_max²+z_max²), θ from 0 to π/2.  R_BL starts exactly at the horizon, so the first
    conformal radius is R_c(r_H) — no white gap between the black hole and the mesh.  When
    conformal=False the original uniform Cartesian (x, z) grid is used.
    The 1 - 1e-4 clip of μ is applied only inside the model input; plotting coordinates use the
    true sinθ and μ (no stripe at x = 0)."""
    if isinstance(models, tuple):
        psi_model = models[0]
        omega_model = models[1]
    else:
        psi_model = models
        omega_model = None
    have_res = isinstance(models, tuple) and len(models) == 3
    if mesh in ("both", "residual") and not have_res:
        print("[plot_results] the residual needs the (Ψ, ω, I) tuple; showing Ψ only")
        mesh = "psi"
    r_H = M + np.sqrt(M**2 - a**2)
    def _to_conf(r):
        rt = np.asarray(r) / M
        at = a / M
        return 0.5 * (rt - 1.0 + np.sqrt(np.maximum(rt**2 - 2.0 * rt + at**2, 0.0)))
    # 1. Evaluation grid ------------------------------------------------------
    if conformal:
        # Spherical grid: R_BL linear in [r_H, R_max], θ linear in [0, π/2].
        R_max = float(np.sqrt(x_max**2 + z_max**2))
        R_BL  = np.linspace(r_H, R_max, n_grid)
        theta = np.linspace(0.0, np.pi / 2.0, n_grid)
        R_grid, theta_grid = np.meshgrid(R_BL, theta)
        sin_theta = np.sin(theta_grid)            # unclipped, exact
        MU        = np.cos(theta_grid)            # unclipped, exact
        Rc_grid   = _to_conf(R_grid)
        X_plot    = Rc_grid * sin_theta
        Z_plot    = Rc_grid * MU
        R         = R_grid                        # BL radius at grid points
    else:
        x = np.linspace(1e-4, x_max, n_grid)
        z = np.linspace(1e-4, z_max, n_grid)
        X_plot, Z_plot = np.meshgrid(x, z)
        R         = np.sqrt(X_plot**2 + Z_plot**2)
        MU        = Z_plot / R                    # unclipped
        sin_theta = X_plot / R                    # unclipped, X/R is exact
    MU_eval = np.clip(MU, 0.0, 1.0 - 1e-12)
    if conformal:
        x_max_plot = float(_to_conf(x_max))
        z_max_plot = float(_to_conf(z_max))
        bh_radius  = float(_to_conf(r_H))
    else:
        x_max_plot, z_max_plot, bh_radius = x_max, z_max, r_H
    theta_line = np.linspace(0.0, np.pi / 2.0, 200)
    # 2. Masks ----------------------------------------------------------------
    mask_exterior = R >= r_H
    U = np.clip((R - r_H) / R, 0.0, 1.0 - 1e-9)
    is_para = (getattr(psi_model, "conf", None) == "PARA") and mask_outside
    if is_para:
        u_b = np.asarray(u_bound(jnp.asarray(MU_eval), psi_model.r_0, psi_model.ν, M, a))
        mask_exterior = mask_exterior & (U <= u_b)
    # 3. Model evaluation -----------------------------------------------------
    u_eval  = U[mask_exterior]
    mu_eval = MU_eval[mask_exterior]
    uμ_pts  = jnp.stack([jnp.array(u_eval), jnp.array(mu_eval)], axis=1)
    psi_vals = np.array(jax.vmap(psi_model)(uμ_pts))
    pred = np.full((n_grid, n_grid), np.nan)
    pred[mask_exterior] = psi_vals
    valid_levels = np.linspace(np.nanmin(psi_vals), np.nanmax(psi_vals), n_contours)
    # PDE residual
    if mesh in ("both", "residual"):
        res = _pde_residual_on_points(models, uμ_pts, M, a, chunk=res_chunk)
        res_grid = np.full((n_grid, n_grid), np.nan)
        res_grid[mask_exterior] = res
        res_grid[~np.isfinite(res_grid)] = np.nan
        fin = res_grid[np.isfinite(res_grid)]
        if residual_signed:
            vmax = np.percentile(np.abs(fin), 99.5)
            res_field, res_cmap = res_grid, (cmap or "RdBu_r")
            res_norm = SymLogNorm(linthresh=vmax * 1e-3, vmin=-vmax, vmax=vmax)
            res_label = r"PDE residual"
        else:
            res_field = np.abs(res_grid)
            af = res_field[np.isfinite(res_field)]
            vmax = np.percentile(af, 99.5)
            vmin = max(np.percentile(af, 0.5), vmax * 1e-10)
            res_cmap, res_norm = (cmap or "afmhot"), LogNorm(vmin=vmin, vmax=vmax)
            res_label = r"$|$PDE residual$|$"
    # Ergosphere / static limit
    r_ergo = M + np.sqrt(np.maximum(0.0, M**2 - (a * np.cos(theta_line))**2))
    x_erg, z_erg = r_ergo * np.sin(theta_line), r_ergo * np.cos(theta_line)
    if conformal:
        Rc_erg = _to_conf(r_ergo)
        x_erg, z_erg = Rc_erg * np.sin(theta_line), Rc_erg * np.cos(theta_line)
    if is_para:
        u_erg  = (r_ergo - r_H) / r_ergo
        u_b_erg = np.asarray(u_bound(jnp.asarray(np.cos(theta_line)),
                                    psi_model.r_0, psi_model.ν, M, a))
        inside_erg = u_erg <= u_b_erg
        x_erg = np.where(inside_erg, x_erg, np.nan)
        z_erg = np.where(inside_erg, z_erg, np.nan)
    # Last flux surface (PARA)
    if is_para:
        μ_line = np.linspace(1e-4, 1.0 - 1e-4, 800)
        u_line = np.minimum(np.asarray(u_bound(jnp.asarray(μ_line),
                                               psi_model.r_0, psi_model.ν, M, a)),
                            1.0 - 1e-9)
        r_line = r_H / (1.0 - u_line)
        if conformal:
            Rc_lfs = _to_conf(r_line)
            x_lfs, z_lfs = Rc_lfs * np.sqrt(1.0 - μ_line**2), Rc_lfs * μ_line
        else:
            x_lfs, z_lfs = r_line * np.sqrt(1.0 - μ_line**2), r_line * μ_line
    # Light surfaces (Q = 0)
    Q = None
    if omega_model is not None:
        omega_vals = np.array(jax.vmap(omega_model)(jnp.atleast_1d(psi_vals)))
        omega_grid = np.full((n_grid, n_grid), np.nan)
        omega_grid[mask_exterior] = omega_vals
        Delta_grid = R**2 - 2.0 * M * R + a**2
        Sigma_grid = R**2 + a**2 * MU**2
        A_grid     = (R**2 + a**2)**2 - a**2 * Delta_grid * sin_theta**2
        Q = (1.0
             - (2.0 * M * R) / Sigma_grid
             + (4.0 * M * a * omega_grid * R * sin_theta**2) / Sigma_grid
             - (omega_grid**2 * A_grid * sin_theta**2) / Sigma_grid)
    # 4. Plotting ------------------------------------------------------------
    mirror = mesh in ("both", "psi_both")
    if figsize is None:
        figsize = (13.0, 6.0) if mirror else (7.0, 6.0)
    fig, ax = plt.subplots(figsize=figsize)
    def _grid(field, sign):
        if sign > 0:
            return X_plot, Z_plot, field
        return -X_plot[:, ::-1], Z_plot[:, ::-1], field[:, ::-1]
    def _mesh(field, sign, cmap_, norm=None):
        Xs, Zs, Fs = _grid(field, sign)
        return ax.pcolormesh(Xs, Zs, Fs, cmap=cmap_, norm=norm,
                             shading="auto", alpha=0.85)
    def _lines(sign):
        Xs, Zs, Fs = _grid(pred, sign)
        ax.contour(Xs, Zs, Fs, levels=valid_levels,
                   colors="darkkhaki", linewidths=1.5)
    def _overlays(sign, label):
        ax.plot(sign * x_erg, z_erg, color="teal", linestyle="--", linewidth=1.6,
                label="Ergosphere" if label else None, zorder=5)
        if is_para:
            ax.plot(sign * x_lfs, z_lfs, color="black", linewidth=1.2, zorder=7)
        if Q is not None:
            Xs, Zs, Qs = _grid(Q, sign)
            ax.contour(Xs, Zs, Qs, levels=[0.0], colors="olive",
                       linewidths=1.6, linestyles="-", zorder=6)
            if label:
                ax.plot([], [], color="olive", linestyle="-", linewidth=1.6,
                        label="Light Surfaces")
    if mirror:
        if mesh == "psi_both":
            pcm_l = _mesh(pred, -1, cmap or "afmhot")
            pcm_r = _mesh(pred, +1, cmap or "afmhot")
            cb_l = fig.colorbar(pcm_l, ax=ax, location="left",
                                fraction=0.046, pad=0.04); cb_l.set_label(r"$\Psi$", fontsize=15)
            cb_r = fig.colorbar(pcm_r, ax=ax, location="right",
                                fraction=0.046, pad=0.04); cb_r.set_label(r"$\Psi$", fontsize=15)
            title_str = rf"$\Psi$  ($a={a:g}M$)"
        else:
            pcm_res = _mesh(res_field, -1, res_cmap, res_norm)
            pcm_psi = _mesh(pred, +1, cmap or "afmhot")
            cb_res = fig.colorbar(pcm_res, ax=ax, location="left",
                                  fraction=0.046, pad=0.04); cb_res.set_label(res_label, fontsize=15)
            cb_psi = fig.colorbar(pcm_psi, ax=ax, location="right",
                                  fraction=0.046, pad=0.04); cb_psi.set_label(r"$\Psi$", fontsize=15)
            title_str = rf"PDE residual (left)  |  $\Psi$ (right)   ($a={a:g}M$)"
        ax.add_patch(plt.Circle((0, 0), bh_radius, color="black", zorder=10))
        _lines(+1)
        if mesh == "psi_both" or lines_on_residual:
            _lines(-1)
        _overlays(+1, True); _overlays(-1, False)
        ax.set_xlim(-x_max_plot, x_max_plot)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))
        ax.set_title(title_str, fontsize=17)
    else:
        if mesh == "psi":
            pcm = _mesh(pred, +1, cmap or "afmhot")
            cbar_label = r"$\Psi$"; title = rf"$\Psi$ ($a={a:g}M$)"; lines = True
        else:
            pcm = _mesh(res_field, +1, res_cmap, res_norm)
            cbar_label = res_label; lines = True
            title = rf"PDE residual, $\Psi$ contours ($a={a:g}M$)"
        cbar = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=15)
        ax.add_patch(plt.Circle((0, 0), bh_radius, color="black", zorder=10))
        if lines:
            _lines(+1)
        _overlays(+1, True)
        ax.set_xlim(0, x_max_plot)
        ax.set_title(title, fontsize=15)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$", fontsize=15)
    ax.set_ylabel(r"$z$", fontsize=15)
    ax.set_ylim(0, z_max_plot)
    ax.legend(loc="upper right", fontsize=13, framealpha=0.7)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig, ax