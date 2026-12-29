from __future__ import annotations

from importlib.resources import files


def read_template(name: str) -> str:
    """
    Return the text of a C file that ships with pyjmpc.

    Parameters
    ----------
    name : str
        File name, for example ``"mpc_qp.c"``.
    """
    return files(__name__).joinpath(name).read_text(encoding="utf-8")
