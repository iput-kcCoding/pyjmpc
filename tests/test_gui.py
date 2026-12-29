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
