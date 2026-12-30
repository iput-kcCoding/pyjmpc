from __future__ import annotations

import tkinter as tk
from tkinter import font, ttk

from pyjmpc.plotting.style import COLOURS, INK, MUTED

SURFACE = "#ffffff"
PANEL = "#f4f5f7"
BORDER = "#cfd4da"
HOVER = "#e6eefb"

#: The first installed family is used
FAMILIES = ("Inter", "Ubuntu", "Noto Sans", "Segoe UI", "DejaVu Sans")
FIXED_FAMILIES = ("Ubuntu Mono", "Noto Sans Mono", "DejaVu Sans Mono")

FONT_HINT = (
    "This Tk draws bitmap fonts without smoothing. For sharp text in conda, run: "
    'conda install -c conda-forge "tk=*=xft*"'
)


def has_smooth_fonts(master: tk.Misc) -> bool:
    """
    Return whether Tk smooths its fonts.

    The default build of Tk in conda for Linux does not (variant ``noxft``).
    """
    if master.tk.call("tk", "windowingsystem") != "x11":
        return True
    try:
        return master.tk.call("::tk::pkgconfig", "get", "fontsystem") == "xft"
    except tk.TclError:
        return False


def apply_theme(master: tk.Tk) -> None:
    """
    Give the window the fonts and colours of the plots.

    Parameters
    ----------
    master : tkinter.Tk
        The window, before its widgets are created.
    """
    if has_smooth_fonts(master):
        installed = set(font.families(master))
        for names, families in (
            (("TkDefaultFont", "TkTextFont", "TkMenuFont"), FAMILIES),
            (("TkFixedFont",), FIXED_FAMILIES),
        ):
            family = next((name for name in families if name in installed), None)
            for name in names if family else ():
                font.nametofont(name, master).configure(family=family, size=10)

    master.configure(background=PANEL)
    style = ttk.Style(master)
    # The default theme of Tk on Linux imitates Motif
    style.theme_use("clam")
    style.configure(
        ".",
        background=PANEL,
        foreground=INK,
        bordercolor=BORDER,
        lightcolor=PANEL,
        darkcolor=PANEL,
        troughcolor=BORDER,
        focuscolor=COLOURS[0],
    )
    style.configure("TButton", background=SURFACE, lightcolor=SURFACE, padding=(10, 4))
    style.map("TButton", background=[("active", HOVER)])
    style.configure("Accent.TButton", background=COLOURS[0], foreground=SURFACE)
    style.map("Accent.TButton", background=[("active", "#1b63b3")])
    style.configure("TNotebook", tabmargins=(0, 4, 0, 0))
    style.configure("TNotebook.Tab", padding=(12, 5), foreground=MUTED)
    style.map(
        "TNotebook.Tab",
        background=[("selected", SURFACE)],
        foreground=[("selected", INK)],
    )
    style.configure("TEntry", fieldbackground=SURFACE, padding=3)
    style.map("TCombobox", fieldbackground=[("readonly", SURFACE)])

    style.configure(
        "Horizontal.TScale",
        background=COLOURS[0],
        bordercolor=BORDER,
        lightcolor=COLOURS[0],
        darkcolor=COLOURS[0],
        gripcount=0,
        sliderlength=16,
        arrowsize=12,
    )
    style.map("Horizontal.TScale", background=[("active", "#1b63b3")])

    # The classic widgets do not follow the ttk theme
    for option, value in {
        "*Menu.background": PANEL,
        "*Menu.relief": "flat",
        "*Menu.activeBackground": HOVER,
        "*Menu.activeForeground": INK,
        "*Text.background": SURFACE,
        "*Text.foreground": INK,
        "*Text.relief": "flat",
        "*Text.padX": 6,
        "*Text.padY": 4,
        "*Text.highlightThickness": 1,
        "*Text.highlightBackground": BORDER,
    }.items():
        master.option_add(option, value)
