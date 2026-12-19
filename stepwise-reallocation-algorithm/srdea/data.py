"""Data of the models: the units, their allocation groups, and the arrays X, Y, B."""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from .config import ROOT, Settings


@dataclass
class Data:
    """Data of one round.  X, Y, B are arrays (units x variables) in the units of the data file."""
    names: list
    groups: np.ndarray           # group label of every unit
    X: np.ndarray                # inputs
    Y: np.ndarray                # desirable outputs
    B: np.ndarray                # undesirable outputs
    labels: dict                 # variable names: {"X": [...], "Y": [...], "B": [...]}

    @property
    def n(self): return len(self.names)
    @property
    def m(self): return self.X.shape[1]
    @property
    def r(self): return self.Y.shape[1]
    @property
    def q(self): return self.B.shape[1]

    def idx(self, name: str) -> int:
        return self.names.index(name)

    def members(self, group) -> np.ndarray:
        return np.where(self.groups == group)[0]

    def group_labels(self) -> list:
        return list(dict.fromkeys(self.groups.tolist()))

    def copy(self) -> "Data":
        return replace(self, X=self.X.copy(), Y=self.Y.copy(), B=self.B.copy())

    def variables(self) -> list:
        return self.labels["X"] + self.labels["Y"] + self.labels["B"]

    def stacked(self) -> np.ndarray:
        """Data vectors g_j = (x_j, y_j, b_j)."""
        return np.hstack([self.X, self.Y, self.B])

    def table(self) -> pd.DataFrame:
        df = pd.DataFrame(self.stacked(), columns=self.variables())
        df.insert(0, "group", self.groups); df.insert(0, "unit", self.names)
        return df


def load(s: Settings) -> Data:
    """Read the data file named in the settings."""
    df = pd.read_csv(ROOT / s.data.file)
    cols = s.data.inputs + s.data.desirable + s.data.undesirable
    if df[cols].isna().any().any() or (df[cols] <= 0).any().any():
        raise ValueError("the models need strictly positive data without missing cells")
    return Data(names=df[s.data.unit_column].tolist(), groups=df[s.data.group_column].to_numpy(),
                X=df[s.data.inputs].to_numpy(float), Y=df[s.data.desirable].to_numpy(float),
                B=df[s.data.undesirable].to_numpy(float),
                labels={"X": list(s.data.inputs), "Y": list(s.data.desirable), "B": list(s.data.undesirable)})
