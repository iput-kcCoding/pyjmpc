from __future__ import annotations

import numpy as np
import pytest

from pyjmpc.gui.session import EXAMPLES, InteractiveSession, Setup


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_demonstration_reaches_its_setpoint(name):
    session = InteractiveSession(EXAMPLES[name])
    samples = [session.step() for _ in range(400)]
    assert all(sample.status >= 0 for sample in samples)
    np.testing.assert_allclose(samples[-1].y, samples[-1].setpoint, atol=0.02)


def test_setup_file(tmp_path):
    setup = next(iter(EXAMPLES.values()))
    setup.save(tmp_path / "setup.json")
    assert Setup.load(tmp_path / "setup.json") == setup


def test_window():
    tkinter = pytest.importorskip("tkinter")
    from pyjmpc.gui.app import Application

    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip("No display")
    application = Application(root)
    application.step_once()
    root.update()
    assert len(application.session.history) == 1
    root.destroy()


def test_bitmap_fonts_are_reported():
    tkinter = pytest.importorskip("tkinter")
    from pyjmpc.gui.theme import has_smooth_fonts

    class Window:
        """Answer like the Tk of conda without Xft."""

        tk = property(lambda self: self)

        def call(self, *words):
            if words == ("tk", "windowingsystem"):
                return "x11"
            raise tkinter.TclError("invalid command name")

    assert not has_smooth_fonts(Window())
