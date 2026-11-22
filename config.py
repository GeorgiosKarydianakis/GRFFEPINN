"""
How the lists are used
----------------------
* main.py: a single run. The FIRST entry of each list is that parameter's default (override any of them with a command-line flag, see ``python main.py --help``).
* sweep.py: one run per element of the Cartesian product of ALL lists below, executed one at a time. To sweep a parameter just add values to its list, e.g.  A = [0.5, 0.9, 0.99]. R_0 and NU are dictionaries of lists keyed by the configuration (MONO / PARA), because the monopole needs a large r_0 and a small nu, while PARA is free.
"""

# ── Configuration: "MONO" (split monopole) or "PARA" (paraboloidal) ───────────────────────────────
CONF = ["PARA"]

# ── PDE parameters ────────────────────────────────────────────────────────────────────────────────
M = [1.0]                      # black-hole mass
A = [0.7]                      # spin a/M
R_0 = {"MONO": [1e3],          # r_0 -> infinity for the monopole (in practice needs to be quite large)
       "PARA": [10.0]}         # free for the paraboloid
NU = {"MONO": [0.1],           # nu for the monopole (needs to be quite small)
      "PARA": [1.0]}           # free for the paraboloid

# ── Network architecture ──────────────────────────────────────────────────────────────────────────
N_HIDDEN = [32]                # width of each hidden layer
NUM_LAYERS = [4]               # number of hidden layers
SEED = [1]                     # PRNG seed (weights + collocation points)

# ── Collocation points and loss weights ───────────────────────────────────────────────────────────
N_PDE = [2**16]                # interior points
N_FAR = [2**8]                 # far-field points
N_R = [2**8]                   # horizon (Znajek) points
N_AXIS = [2**8]                # axis (μ = 1) BC points   — used when ANSATZE = False
N_BC = [2**8]                  # u_bound(μ) BC points     — used when ANSATZE = False
LAMBDA_FAR = [1.0]             # weight of the far-field term
LAMBDA_ZNAJEK = [0.0]          # weight of the horizon Znajek term
LAMBDA_BC = [1.0]              # weight of the BC terms    — used when ANSATZE = False
EPS_U = [1e-3]                 # epsilon_u : u-margin of the domain / far-field / horizon points
EPS_MU = [1e-3]                # epsilon_mu: mu-margin of the domain

# ── Supervised pre-training ───────────────────────────────────────────────────────────────────────
N_PRETRAIN = [1_000]           # Steps of the supervised fit (0 = skip)
LR_PRETRAIN = [1e-3]

# ── Alternating cycles ────────────────────────────────────────────────────────────────────────────
PHASE_A = [("psi",)]           # models trained in phase A (the others are frozen)
PHASE_B = [("omega", "i")]     # models trained in phase B (the others are frozen)

# ── Second-order training ─────────────────────────────────────────────────────────────────────────
N_CYCLES = [20]                # complete A -> B cycles
STEPS_A = [400]                # max quasi-Newton iterations per phase-A segment
STEPS_B = [100]                # max quasi-Newton iterations per phase-B segment
METHOD = ["ssbroyden", "ssbfgs"]# "ssbroyden" or "ssbfgs"
RTOL = [1e-13]
ATOL = [1e-13]

# ── Registry used by main.py / sweep.py (command-line flag name -> list) ──────────────────────────
PARAMS = {
    "conf": CONF, "M": M, "a": A, "r0": R_0, "nu": NU,
    "n_hidden": N_HIDDEN, "num_layers": NUM_LAYERS, "seed": SEED,
    "n_pde": N_PDE, "n_far": N_FAR, "n_r": N_R,
    "n_axis": N_AXIS, "n_bc": N_BC,
    "lambda_far": LAMBDA_FAR, "lambda_znajek": LAMBDA_ZNAJEK, "lambda_bc": LAMBDA_BC,
    "eps_u": EPS_U, "eps_mu": EPS_MU,
    "n_pretrain": N_PRETRAIN, "lr_pretrain": LR_PRETRAIN,
    "phase_a": PHASE_A, "phase_b": PHASE_B,
    "n_cycles": N_CYCLES, "steps_a": STEPS_A, "steps_b": STEPS_B,
    "method": METHOD, "rtol": RTOL, "atol": ATOL,
}

# ── Run options (not swept; also available as a main.py / sweep.py flag) ────
OUT_DIR = "bh_experiments"     # parent directory of the run folders
ANSATZE = True                 # hard BCs in the models (True) vs soft BC losses (False)
PLOTS = True                   # write the figures
CYCLE_PLOTS = True             # also write a Psi/residual figure after every cycle
SAVE_MODEL = True              # write models.eqx
GRID_CYCLE = 128               # plot grid of the per-cycle figures
GRID_FINAL = 256               # plot grid of the final figure
