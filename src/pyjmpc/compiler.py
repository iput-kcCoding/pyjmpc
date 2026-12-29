from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from pyjmpc.exceptions import CodeGenerationError
from pyjmpc.logger import logger

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_FLAGS = ("-std=c99", "-O2", "-fPIC")


def find_compiler() -> str:
    """
    Return the path of a C compiler.

    The environment variable ``CC`` is tried first, then ``gcc``, ``clang`` and ``cc``.
    """
    for name in (os.environ.get("CC"), "gcc", "clang", "cc"):
        path = shutil.which(name) if name else None
        if path:
            return path
    raise CodeGenerationError("No C compiler found. Install gcc or set CC")


def run_compiler(arguments: Sequence[str], directory: Path) -> None:
    """Run the C compiler in a directory and raise an error if it fails."""
    command = [find_compiler(), *arguments]
    logger.debug("Compile: %s", " ".join(command))
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    if result.returncode:
        raise CodeGenerationError(f"Compilation failed:\n{result.stderr}")


def cache_directory() -> Path:
    """Directory for compiled libraries, ``PYJMPC_CACHE`` or the user cache."""
    base = os.environ.get("PYJMPC_CACHE")
    if base is None:
        root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        base = Path(root) / "pyjmpc"
    path = Path(base)
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_shared_library(
    sources: Mapping[str, str], flags: Sequence[str] = ()
) -> ctypes.CDLL:
    """
    Compile C sources into a shared library and load it.

    Parameters
    ----------
    sources : mapping
        File name and text of every source and header file.
    flags : sequence of str, optional
        Extra compiler flags.

    Returns
    -------
    ctypes.CDLL
        The library. Equal sources and flags are compiled only once.
    """
    content = repr((sorted(sources.items()), list(flags), _FLAGS, find_compiler()))
    key = hashlib.sha256(content.encode()).hexdigest()[:24]
    if key not in _LIBRARIES:
        suffix = ".dll" if sys.platform == "win32" else ".so"
        target = cache_directory() / f"pyjmpc_{key}{suffix}"
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as name:
                directory = Path(name)
                for file_name, text in sources.items():
                    (directory / file_name).write_text(text, encoding="utf-8")
                c_files = [n for n in sources if n.endswith(".c")]
                arguments = [*_FLAGS, *flags, "-shared", *c_files, "-lm", "-o", "lib"]
                run_compiler(arguments, directory)
                # Renaming is atomic, so parallel processes never load half a file
                os.replace(directory / "lib", target)
        _LIBRARIES[key] = ctypes.CDLL(str(target))
    return _LIBRARIES[key]
