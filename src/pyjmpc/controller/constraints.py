from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pyjmpc.exceptions import OptionError


@dataclass
class Constraints:
    """
    Limits on inputs and outputs. ``inf`` switches off a single limit.

    Parameters
    ----------
    inputs : array_like, optional
        One row ``[u_min, u_max, du_max]`` for each manipulated input. ``du_max`` is
        the largest change in one sample.
    outputs : array_like, optional
        One row ``[y_min, y_max]`` for each output.
    soft_weights : array_like, optional
        One weight for each output. A finite weight turns the limits of that output
        into soft constraints, ``inf`` keeps them hard.
    """

    inputs: ArrayLike | None = None
    outputs: ArrayLike | None = None
    soft_weights: ArrayLike | None = None

    def validated(self, n_manipulated: int, n_outputs: int) -> tuple[np.ndarray, ...]:
        """
        Check the sizes and values and fill in missing limits.

        Returns
        -------
        tuple of numpy.ndarray
            Input limits, output limits and soft weights.
        """
        u = _table(self.inputs, n_manipulated, [-np.inf, np.inf, np.inf], "Input")
        y = _table(self.outputs, n_outputs, [-np.inf, np.inf], "Output")
        if np.any(u[:, 0] >= u[:, 1]) or np.any(y[:, 0] >= y[:, 1]):
            raise OptionError("A lower limit is not below its upper limit")
        if np.any(u[:, 2] <= 0):
            raise OptionError("The largest input change must be positive")
        if self.soft_weights is None:
            return u, y, np.full(n_outputs, np.inf)
        weights = np.asarray(self.soft_weights, dtype=float).ravel()
        if weights.size != n_outputs:
            raise OptionError(f"Expected {n_outputs} soft weights, got {weights.size}")
        if np.any(weights <= 0):
            raise OptionError("Soft weights must be positive")
        if np.any(np.isfinite(weights) & np.all(np.isinf(y), axis=1)):
            raise OptionError("A soft weight is set for an output without limits")
        return u, y, weights


def _table(value: ArrayLike | None, rows: int, default: list[float], name: str):
    if value is None:
        return np.tile(default, (rows, 1))
    table = np.atleast_2d(np.asarray(value, dtype=float))
    if table.shape != (rows, len(default)):
        raise OptionError(
            f"{name} constraints need {rows} rows and {len(default)} columns, "
            f"got {table.shape}"
        )
    if np.any(np.isnan(table)):
        raise OptionError(f"{name} constraints contain NaN")
    return table
