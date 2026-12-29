from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pyjmpc.exceptions import OptionError
from pyjmpc.logger import logger
from pyjmpc.models.state_space import StateSpace


@dataclass
class PredictionMatrices:
    """
    Matrices of ``Y = F dx + Phi dU + Phi_d dd`` over the prediction horizon.

    Attributes
    ----------
    F, Phi, Phi_d : numpy.ndarray
        Effect of the augmented state, of the input moves and of the change of the
        measured disturbance on all outputs.
    """

    F: np.ndarray
    Phi: np.ndarray
    Phi_d: np.ndarray


def move_blocks(prediction_horizon: int, control_horizon: int | Sequence[int]):
    """
    Return the number of samples between the input moves.

    A number ``Nc`` means one move in each of the first ``Nc`` samples. A sequence is
    a blocking vector, which is cut or extended to the prediction horizon.

    Parameters
    ----------
    prediction_horizon : int
        Number of predicted samples.
    control_horizon : int or sequence of int
        Number of moves, or the length of each block.

    Returns
    -------
    list of int
        Sample at which each move takes place, starting with 0.
    """
    if prediction_horizon < 1:
        raise OptionError("The prediction horizon must be at least 1")
    if np.ndim(control_horizon) == 0:
        moves = int(control_horizon)
        if not 1 <= moves <= prediction_horizon:
            raise OptionError("The control horizon must lie between 1 and Np")
        return list(range(moves))
    blocks = [int(n) for n in control_horizon]
    if not blocks or min(blocks) < 1:
        raise OptionError("Each block must be at least one sample long")
    if len(blocks) == 1:
        return list(range(min(blocks[0], prediction_horizon)))
    if sum(blocks) != prediction_horizon:
        logger.warning(
            "Move blocks add up to %d, adjusted to Np = %d",
            sum(blocks),
            prediction_horizon,
        )
    starts = np.concatenate([[0], np.cumsum(blocks)])
    if starts[-1] >= prediction_horizon:
        starts = starts[:-1]
    return [int(s) for s in starts if s < prediction_horizon]


def build_prediction(
    augmented: StateSpace,
    prediction_horizon: int,
    moves: Sequence[int],
    manipulated: np.ndarray,
    disturbances: np.ndarray,
) -> PredictionMatrices:
    """
    Stack the predictions of an augmented model.

    Parameters
    ----------
    augmented : :class:`StateSpace`
        Model from :meth:`StateSpace.augment`.
    prediction_horizon : int
        Number of predicted samples.
    moves : sequence of int
        Sample of each input move.
    manipulated, disturbances : numpy.ndarray
        Indices of the manipulated inputs and of the measured disturbances.

    Returns
    -------
    :class:`PredictionMatrices`
        The prediction matrices.
    """
    A, B, C = augmented.A, augmented.B, augmented.C
    p, m = C.shape[0], len(manipulated)
    powers = [C]
    for _ in range(prediction_horizon):
        powers.append(powers[-1] @ A)
    F = np.vstack(powers[1:])
    response = np.vstack(powers[:-1]) @ B
    Phi = np.zeros((prediction_horizon * p, len(moves) * m))
    for block, sample in enumerate(moves):
        rows = (prediction_horizon - sample) * p
        Phi[sample * p :, block * m : (block + 1) * m] = response[:rows][:, manipulated]
    return PredictionMatrices(F, Phi, response[:, disturbances])
