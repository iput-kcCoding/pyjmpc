from __future__ import annotations


def main() -> None:
    """Open the graphical interface. Tkinter is loaded only here."""
    from pyjmpc.gui.app import main as run

    run()
