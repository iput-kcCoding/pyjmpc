from __future__ import annotations

import logging

logger = logging.getLogger("pyjmpc")
logger.addHandler(logging.NullHandler())


def set_logging_level(level: str | int) -> None:
    """
    Show log messages of pyjmpc on the console.

    Parameters
    ----------
    level : str or int
        A level of the :mod:`logging` module, for example ``"INFO"``.
    """
    if not any(type(h) is logging.StreamHandler for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
