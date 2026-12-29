from __future__ import annotations


class PyjmpcError(Exception):
    """Base class of all errors raised by pyjmpc."""


class ModelError(PyjmpcError):
    """A plant or controller model is inconsistent or not supported."""


class OptionError(PyjmpcError):
    """An option or a tuning parameter is not valid."""


class SolverError(PyjmpcError):
    """A numerical method failed and no usable result exists."""


class CodeGenerationError(PyjmpcError):
    """C code could not be generated, compiled or loaded."""
