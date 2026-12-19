# Stepwise reallocation with endogenous frontier updating — code of Algorithm 1

This folder contains the code of Algorithm 1 of the paper *Stepwise-reallocation data envelopment
analysis with endogenous frontier updating*, its settings, and the data it is run on (34 ports of
the Yangtze River and Pearl River economic belts, 2022).

It contains the procedure only: the stratification, the target selection, the inverse step, the
choice of the receiving group, Stage 0 and the pre-round weights, the models of the receiving and
the adjusting group, and the budget variant.

## Install and run

Python 3.10 or later is needed. All solvers are open source and are installed with the packages;
no licence is needed.

```bash
pip install -r requirements.txt
python run.py
```

On Windows, write `py -m pip install -r requirements.txt` and `py run.py`.

| Command | What it runs |
|---|---|
| `python run.py` | Algorithm 1 for the focal units listed in `settings.yaml` (Fuyang and Liuzhou) |
| `python run.py Hefei Wuhan` | Algorithm 1 for the units named, each as the focal unit |
| `python run.py --budget 0` | the budget variant with rate `kappa = 0` (any rate can be given) |

A run of the two focal ports takes a few seconds. It prints the target, the receiving group and
the layer of the focal unit in every round, and writes the outputs to `results/<unit>/`
(budget variant: `results_budget_<kappa>/<unit>/`). The folder `results/` holds the outputs of
`python run.py` with the settings as they are.

## Where each line of Algorithm 1 is

| Line of Algorithm 1 | Step | File and function |
|---|---|---|
| 1, 8, 12, 15 | stratification into layers (CCR model, undesirable output on the input side) | `srdea/dea.py`: `ccr`, `stratify` |
| 2 | loop until the focal unit is in `E^0` or the round cap is reached | `srdea/algorithm.py`: `run_path` |
| 3–4 | eigenspace of the layer above, nearest unit as the target | `srdea/target.py`: `select_target` |
| 5 | move of the focal unit to its target, input gap `C_o` | `srdea/algorithm.py`: `run_round` |
| 6 | inverse step, expected output gaps `R_o`, `D_o` | `srdea/gaps.py`: `inverse_step` |
| 7 | reinvestment stage, receiving group | `srdea/gaps.py`: `group_gains`, `choose_receiving_group` |
| 9 | Stage 0 (`eps*`) and the closed-form check (`eps_AT`) | `srdea/weights.py`: `stage0`, `eps_closed_form` |
| 10 | pre-round common weights and scores | `srdea/weights.py`: `yardstick` |
| 11 | model of the receiving group, Stages 1 to 4; budget variant | `srdea/receiving.py`: `solve_receiving` |
| 13 | model of the adjusting group and its selection stage | `srdea/adjusting.py`: `solve_adjusting` |
| 14 | update of the data | `srdea/algorithm.py`: `run_round` |

The remaining files: `srdea/prog.py` is a small modelling layer over the three solvers,
`srdea/data.py` reads the data file, `srdea/config.py` reads `settings.yaml`, and
`srdea/report.py` writes the outputs.

## Inputs

* `data/ports_2022.csv`: one row per unit with its allocation group, three inputs, two desirable
  outputs and one undesirable output (see `data/README.md`).
* `settings.yaml`: the focal units and every parameter of the algorithm, i.e., the share of the
  variance that fixes the eigenvalue threshold, `eps = eps*/10`, `eps_0`, `sigma`, `tol`, the round
  cap, the budget rate `kappa`, and the tolerances, time limit and seed of the solvers.

To run the algorithm on other data, give a file with the same layout and name its columns in the
`data` section of `settings.yaml`. All values must be strictly positive.

## Outputs

For every focal unit:

| File | Content |
|---|---|
| `rounds.csv` | one row per round: layer of the focal unit at the start and the end, target, its distance, number of components retained, share of the variance, `eta_bar`, gaps `C_o`, `R_o`, `D_o`, efficiency of every group before and after the gaps, receiving group, `eps*`, `eps_AT`, `eps`, pre-round weights, optimal weights of Stage 3, `delta*`, `xi*`, `Pi*`, method, status and optimality gap of every stage, balance slacks, retirement, number of other units that move up or down a layer, totals of the system at the start and the end of the round, time |
| `allocations.csv` | allocation of every unit and variable in every round, with the value before and after, the group of the unit (receiving or adjusting), its layer and its score under the pre-round weights before and after |
| `states.csv` | data and layer of every unit at the start (round 0) and after every round |
| `summary.json` | the path of the focal unit: rounds, layers, targets, receiving groups |

## How the programs are solved

Linear programs are solved with HiGHS and the convex quadratic programs of the selection stages
with Clarabel. Stages 1 to 3 of the receiving group are bilinear (weight × allocation). Each has a
bound that needs no branching: 0 for Stages 1 and 2, the linear relaxation for Stage 3. A stage is
first solved as a linear program with the weights fixed; if its value attains the bound, the
solution is a global optimum and the gap is 0 (`bound attained (linear program)` in `rounds.csv`).
Otherwise the stage is solved by the spatial branch-and-bound of SCIP and the gap of the solver is
recorded.

The results in `results/` were obtained with Python 3.13, NumPy 2.5, SciPy 1.18, HiGHS 1.16
(`highspy`), Clarabel 0.11 and SCIP 10 (PySCIPOpt 6.3).

## Licence

MIT, see `LICENSE`.
