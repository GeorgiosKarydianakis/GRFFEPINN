# GRFFEPINN | General Relativistic Force-Free Electrodynamics with Physics-Informed Neural Networks
<img width="1673" height="941" alt="GRFFEPINN" src="https://github.com/user-attachments/assets/829d0d67-4696-460a-b76f-b3279eb33493" />


## Requirements & installation

```
# 1. Create and activate a virtual environment
# Conda (recommended)
conda create -n GRFFEPINNenv python=3.14 anaconda
# or, without conda
python -m venv env
source env/bin/activate        # Linux / macOS
# env\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt
```
## Contents
```
GRFFEPINN/
├── config.py          # ← Edit this to configure your experiments
├── main.py            # Run a single experiment with manually set parameters
├── sweep.py           # Multi-experiment sweep orchestrator
├── requirements.txt
└── bh_src/
    ├── sampling.py    # Collocation-point generators
    ├── __init__.py
    ├── io.py          # Model save / load utilities
    ├── models.py      # Neural network definitions
    ├── physics.py     # Functions, PDE & BC residuals
    ├── pretrain.py    # Supervised training scheme
    ├── training.py    # Main, second order optimization training
    ├── utils.py       # aliases
    └── plot_utils.py  # Definition of all visual-related functions
TODO!
```
