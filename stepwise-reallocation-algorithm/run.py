"""Run Algorithm 1.

    python run.py                    the focal units listed in settings.yaml
    python run.py Fuyang             one or more units given by name
    python run.py --budget 0         budget variant with rate kappa = 0 (also 0.1, 0.2, ...)

The outputs of every round are written to results/<unit>/ (budget variant: results_budget_<kappa>/<unit>/).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srdea.config import load_settings
from srdea.data import load
from srdea.algorithm import run_path
from srdea.report import save_path, summary

ap = argparse.ArgumentParser(description="Algorithm 1: stepwise reallocation with endogenous frontier updating")
ap.add_argument("units", nargs="*", help="focal units (default: focal_units of settings.yaml)")
ap.add_argument("--budget", type=float, default=None, metavar="KAPPA", help="budget variant with this rate")
args = ap.parse_args()

s = load_settings()
out = "results"
if args.budget is not None:
    s = s.with_changes(model__budget=True, model__kappa=args.budget)
    out = f"results_budget_{args.budget:g}"
d = load(s)
unknown = [u for u in args.units if u not in d.names]
if unknown:
    sys.exit(f"unknown unit(s): {', '.join(unknown)}. Units of the data file: {', '.join(d.names)}")
for unit in args.units or s.focal_units:
    print(unit)
    path = run_path(d, unit, s, verbose=True)
    save_path(path, f"{out}/{unit}")
    r = summary(path)
    print(f"  {r['status']} after {r['rounds']} round(s); layers {r['layers']}; targets {r['targets'] or 'none'}")
print(f"outputs written to {out}/")
