"""Take the screenshots of the graphical interface. Needs a display and ImageMagick."""

from __future__ import annotations

import subprocess
import tkinter as tk
from pathlib import Path

from pyjmpc.gui.app import Application
from pyjmpc.gui.session import EXAMPLES

OUTPUT = Path(__file__).parents[1] / "screenshots"


def main() -> None:
    """Run some demonstrations and save the window after each of them."""
    root = tk.Tk()
    root.geometry("1180x800+0+0")
    application = Application(root)
    names = list(EXAMPLES)

    def shoot(name: str, tab) -> None:
        application.tabs.select(tab)
        root.update()
        root.update()
        file = str(OUTPUT / f"{name}.png")
        subprocess.run(["import", "-window", "root", "-crop", "1180x822+0+0", file])

    for name, demo, tab, change in (
        ("overview", names[0], 0, -0.5),
        ("models", names[0], 1, -0.5),
        ("live", names[2], application.live_tab, 0.5),
        ("aircraft", names[4], 0, 2.0),
    ):
        application.show_setup(EXAMPLES[demo])
        tab = application.live_tab if name == "live" else tab
        for k in range(60):
            application.step_once()
            if k == 35:
                application.session.setpoint[0] *= change
        shoot(name, tab)
    root.destroy()


if __name__ == "__main__":
    main()
