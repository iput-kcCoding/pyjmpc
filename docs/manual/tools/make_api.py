"""
Write the API chapter from the docstrings of the installed package.

Run ``python tools/make_api.py`` in the manual folder after changing the package. Only
public classes, functions and methods with a docstring are listed.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import re
from pathlib import Path

OUTPUT = Path(__file__).parents[1] / "chapters" / "07_api_generated.tex"
# Package, title, and the names to document in this order
MODULES = {
    "models": ("Models", ["StateSpace", "TransferFunction", "NonlinearModel"]),
    "controller": (
        "Controller",
        ["ModelPredictiveController", "Constraints", "ControllerOptions", "ControlAction"],
    ),
    "simulation": ("Simulation", ["Simulation", "SimulationResult"]),
    "solvers": (
        "Quadratic programming solvers",
        [
            "create_solver",
            "kkt_residuals",
            "QPSolver",
            "QPSolution",
            "ExitFlag",
            "MehrotraSolver",
            "WrightSolver",
            "HildrethSolver",
            "CompiledSolver",
            "CasadiSolver",
        ],
    ),
    "codegen": (
        "Code generation",
        [
            "generate_code",
            "verify_code",
            "GeneratedCode",
            "CompiledController",
            "ProcessorInTheLoop",
        ],
    ),
    "blocks": (
        "Block diagrams",
        [
            "BlockDiagram",
            "Block",
            "Source",
            "Function",
            "ControllerBlock",
            "PlantBlock",
        ],
    ),
    "plotting": (
        "Plots and animations",
        [
            "plot_result",
            "plot_timing",
            "compare_results",
            "ScrollPlot",
            "PendulumAnimation",
            "HelicopterAnimation",
            "ReactorAnimation",
            "save_animation",
        ],
    ),
    "gui.session": (
        "Interactive session",
        ["Setup", "InteractiveSession", "Sample", "suggest_sample_time"],
    ),
    "battery": (
        "Battery case study",
        [
            "ChargingModel",
            "ChargingSetup",
            "charging_controller",
            "linear_model",
            "ConstantCurrentConstantVoltage",
            "ScheduledController",
        ],
    ),
    "exceptions": (
        "Exceptions",
        ["PyjmpcError", "ModelError", "OptionError", "SolverError", "CodeGenerationError"],
    ),
}
SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "→": r"$\rightarrow$",
    "³": r"\textsuperscript{3}",
}
SECTIONS = ("Parameters", "Attributes", "Returns", "Raises")


def escape(text: str) -> str:
    """Escape characters that are special in LaTeX."""
    return "".join(SPECIAL.get(character, character) for character in text)


def prose(text: str) -> str:
    """Convert docstring text, with literals in double backquotes."""
    text = re.sub(r":(?:class|func|meth):`~?(?:pyjmpc\.)?([^`]+)`", r"``\1``", text)
    parts = re.split(r"``(.+?)``", " ".join(text.split()))
    for i, part in enumerate(parts):
        part = escape(part)
        # Straight quotes would all be set as closing quotes.
        parts[i] = rf"\code{{{part}}}" if i % 2 else re.sub(r'"(.*?)"', r"``\1''", part)
    return "".join(parts)


def parse(docstring: str) -> tuple[list[str], dict[str, list[tuple[str, str, str]]]]:
    """Split a NumPy docstring into paragraphs and sections."""
    docstring = inspect.cleandoc(docstring).split("\nExamples\n---")[0]
    lines = docstring.splitlines()
    text, sections, target = [], {}, None
    i = 0
    while i < len(lines):
        is_title = i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1])
        if is_title and lines[i] in SECTIONS:
            target = sections.setdefault(lines[i], [])
            i += 2
            continue
        line = lines[i]
        if target is None:
            text.append(line)
        elif line and not line.startswith(" "):
            name, _, kind = line.partition(" : ")
            target.append([name, kind, ""])
        elif line and target:
            target[-1][2] += " " + line.strip()
        i += 1
    paragraphs = [p for p in "\n".join(text).split("\n\n") if p.strip()]
    return paragraphs, sections


def signature(function, skip_self: bool) -> str:
    """Return the arguments of a callable as LaTeX."""
    parts = []
    for parameter in inspect.signature(function).parameters.values():
        if skip_self and parameter.name in ("self", "cls"):
            continue
        name = {"VAR_KEYWORD": "**", "VAR_POSITIONAL": "*"}.get(parameter.kind.name, "")
        text = rf"\textit{{{escape(name + parameter.name)}}}"
        if parameter.default is not inspect.Parameter.empty:
            default = parameter.default
            if "factory" in repr(default):
                text += r"=\textit{\ldots}"
            else:
                text += "=" + escape(repr(default))
        parts.append(text)
    return ", ".join(parts)


def body(docstring: str) -> list[str]:
    """Return the LaTeX of a docstring."""
    paragraphs, sections = parse(docstring)
    output = [prose(p) + "\n" for p in paragraphs]
    for title, entries in sections.items():
        output.append(rf"\begin{{apifields}}{{{title}}}")
        for name, kind, description in entries:
            if not kind:
                label = re.sub(r":class:`(.+)`", r"\1", name)
                output.append(rf"\item[\code{{{escape(label)}}}] {prose(description)}")
            else:
                output.append(
                    rf"\item[\code{{{escape(name)}}}] (\textit{{{prose(kind)}}}) "
                    rf"{prose(description)}"
                )
        output.append(r"\end{apifields}")
    return output


def entry(kind: str, name: str, arguments: str | None, docstring: str) -> list[str]:
    """Return one documented object."""
    call = "" if arguments is None else f"({arguments})"
    prefix = rf"\textit{{{kind}}} " if kind else ""
    return [
        rf"\begin{{apientry}}{{{prefix}\apiname{{{escape(name)}}}{call}}}",
        *body(docstring),
    ]


def document_class(cls, path: str) -> list[str]:
    """Document a class with its public methods and properties."""
    is_plain = issubclass(cls, Exception)
    arguments = None if is_plain or inspect.isabstract(cls) else signature(cls, False)
    kind = "exception" if is_plain else "class"
    output = [rf"\index{{{escape(cls.__name__)}}}"]
    output += entry(kind, f"{path}.{cls.__name__}", arguments, cls.__doc__)
    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(member, property) and member.__doc__:
            output += entry("property", name, None, member.__doc__)
        elif isinstance(member, classmethod):
            function = member.__func__
            output += entry("classmethod", name, signature(function, True), function.__doc__)
        elif inspect.isfunction(member) and member.__doc__:
            output += entry("", name, signature(member, True), member.__doc__)
        else:
            continue
        output.append(r"\end{apientry}")
    output.append(r"\end{apientry}")
    return output


def main() -> None:
    """Write the generated chapter."""
    output = ["% Generated by tools/make_api.py. Do not edit by hand."]
    for name, (title, items) in MODULES.items():
        path = f"pyjmpc.{name}"
        module = importlib.import_module(path)
        output += [
            rf"\section{{{title}}}",
            rf"\label{{sec:api-{name.replace('.', '-')}}}",
            rf"Module \code{{{escape(path)}}}.",
            "",
        ]
        for item_name in items:
            item = getattr(module, item_name)
            if inspect.isclass(item):
                assert item.__doc__ or dataclasses.is_dataclass(item)
                output += document_class(item, path)
            else:
                output.append(rf"\index{{{escape(item_name)}}}")
                output += entry(
                    "", f"{path}.{item_name}", signature(item, False), item.__doc__
                )
                output.append(r"\end{apientry}")
    OUTPUT.write_text("\n".join(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
