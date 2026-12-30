"""Opening the trained tables of data/*.npz.

A table and the code that reads it belong together: when the features change, FEATURES goes up, and a table made
for another version is refused by name instead of giving wrong numbers or an error deep inside numpy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FEATURES = 6             # version of the feature functions in view, linear and collocation


class StaleTable(RuntimeError):
    """A table in data/ was made for another version of the code."""


def open_table(path: Path | str, needed: tuple[str, ...], tool: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        version = int(z["features"]) if "features" in z.files else 0
        missing = [k for k in needed if k not in z.files]
        if version != FEATURES or missing:
            why = f"it was made for feature set {version}, this code has feature set {FEATURES}" if version != FEATURES else "it lacks " + ", ".join(missing)
            raise StaleTable(f"{path} does not fit this version of the engine: {why}. Rebuild it with {tool}, or take the file of the same commit.")
        return {k: z[k] for k in needed}
