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
```
## Performing a single experiment
In `config.py`, set lists for the parameters you want to explore. To perform a single experiment, simply run `main.py`. The **first** element of each list in `config.py` will be used. 
## Performing multiple experiments
Running `sweep.py` **sequentially** sweeps through all elements in the lists. The option ``--no-cycle-plots`` is recommended if several experiments are to be conducted. The option `--dry-run`` lists the runs without performing them.
## Citation

If you find the code useful in your research, please cite the corresponding paper:

```
@misc{karydianakis2026blackholemagnetospheresresolved,
      title={Black Hole Magnetospheres Resolved with Physics-Informed Neural Networks}, 
      author={Georgios Karydianakis and Spyros Rigas and Ioannis Contopoulos and Antonios Nathanail},
      year={2026},
      eprint={2612.43218},
      archivePrefix={arXiv},
      primaryClass={gr-qc},
      url={https://arxiv.org/abs/2612.43218}, 
}
```
