from __future__ import annotations

import json
import tkinter as tk
from copy import deepcopy
from tkinter import filedialog, messagebox, scrolledtext, ttk

import numpy as np

from pyjmpc.exceptions import PyjmpcError
from pyjmpc.gui.session import (
    EXAMPLES,
    InteractiveSession,
    Sample,
    Setup,
    suggest_sample_time,
)
from pyjmpc.gui.theme import FONT_HINT, apply_theme, has_smooth_fonts
from pyjmpc.solvers import SOLVER_NAMES, ExitFlag


def _format(values) -> str:
    """Write a vector as ``1, 2`` and a matrix as ``1, 2; 3, 4``."""
    if len(values) and np.ndim(values[0]):
        return "; ".join(_format(row) for row in values)
    return ", ".join(f"{value:g}" for value in values)


def _parse(text: str, rows: bool = False, kind: type = float) -> list:
    if rows:
        return [_parse(row, kind=kind) for row in text.split(";") if row.strip()]
    return [kind(part) for part in text.replace(",", " ").split()]


class Application(ttk.Frame):
    """
    Interactive tuning of a controller (``jMPCtool`` in jMPC).

    Parameters
    ----------
    master : tkinter.Tk
        The window.
    setup : :class:`Setup`, optional
        What to show first.
    """

    #: Label, attribute of Setup, whether it is a table, and type of the values
    FIELDS = (
        ("Prediction horizon", "prediction_horizon", False, int),
        ("Control horizon or blocks", "control_horizon", False, int),
        ("Sample time [s]", "sample_time", False, float),
        ("Input weights", "input_weights", False, float),
        ("Output weights", "output_weights", False, float),
        ("Input limits (min, max, change)", "input_limits", True, float),
        ("Output limits (min, max)", "output_limits", True, float),
        ("Soft constraint weight (empty: hard)", "soft_weight", False, float),
        ("Estimator gain (empty: off)", "estimator", False, float),
        ("Initial setpoint", "setpoint", False, float),
        ("Window [s]", "window", False, float),
    )

    def __init__(self, master: tk.Tk, setup: Setup | None = None):
        apply_theme(master)
        super().__init__(master, padding=8)
        self.session: InteractiveSession | None = None
        self.running = False
        self._entries: dict[str, tk.StringVar] = {}
        master.title("pyjmpc: interactive model predictive control")
        self.grid(sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_menu(master)
        self._build_controls()
        self._build_plots()
        self.show_setup(setup or next(iter(EXAMPLES.values())))
        if not has_smooth_fonts(master):
            self.write(FONT_HINT)

    def _build_menu(self, master: tk.Tk) -> None:
        menu = tk.Menu(master)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open setup ...", command=self.open_setup)
        file_menu.add_command(label="Save setup ...", command=self.save_setup)
        file_menu.add_command(label="Export data ...", command=self.export_data)
        file_menu.add_command(label="Export C code ...", command=self.export_code)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=master.destroy)
        menu.add_cascade(label="File", menu=file_menu)
        examples = tk.Menu(menu, tearoff=False)
        for name, setup in EXAMPLES.items():
            examples.add_command(label=name, command=lambda s=setup: self.show_setup(s))
        menu.add_cascade(label="Examples", menu=examples)
        master.config(menu=menu)

    def _build_controls(self) -> None:
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 6))
        buttons = ttk.Frame(left)
        buttons.grid(sticky="ew", pady=(0, 6))
        self.start_button = ttk.Button(
            buttons, text="Start", style="Accent.TButton", command=self.toggle
        )
        self.start_button.grid(row=0, column=0)
        ttk.Button(buttons, text="Single step", command=self.step_once).grid(
            row=0, column=1, padx=4
        )
        ttk.Button(buttons, text="Reset", command=self.apply).grid(row=0, column=2)

        self.tabs = ttk.Notebook(left)
        self.tabs.grid(sticky="nsew")
        left.rowconfigure(1, weight=1)
        tuning = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(tuning, text="Controller")
        for row, (label, name, _, _) in enumerate(self.FIELDS):
            ttk.Label(tuning, text=label).grid(row=row, column=0, sticky="w")
            self._entries[name] = tk.StringVar()
            entry = ttk.Entry(tuning, textvariable=self._entries[name], width=26)
            entry.grid(row=row, column=1, pady=2)
            entry.bind("<Return>", lambda event: self.apply())
        row = len(self.FIELDS)
        ttk.Label(tuning, text="Solver").grid(row=row, column=0, sticky="w")
        self.solver = tk.StringVar()
        ttk.Combobox(
            tuning,
            textvariable=self.solver,
            values=SOLVER_NAMES,
            width=24,
            state="readonly",
        ).grid(row=row, column=1, pady=2)
        ttk.Button(tuning, text="Suggest sample time", command=self.suggest).grid(
            row=row + 1, column=0, sticky="w", pady=(8, 0)
        )
        ttk.Button(tuning, text="Apply", command=self.apply).grid(
            row=row + 1, column=1, sticky="e", pady=(8, 0)
        )

        models = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(models, text="Models")
        self.model_text = {}
        for name in ("plant", "model"):
            ttk.Label(models, text=f"Continuous {name} (JSON)").grid(sticky="w")
            text = scrolledtext.ScrolledText(
                models, width=46, height=11, font="TkFixedFont"
            )
            text.grid(pady=(0, 6))
            self.model_text[name] = text

        self.live_tab = ttk.Frame(self.tabs, padding=6)
        self.live_tab.columnconfigure(0, weight=1)
        self.tabs.add(self.live_tab, text="Simulation")
        self.console = tk.Text(left, width=48, height=6, wrap="word", state="disabled")
        self.console.configure(font="TkTextFont")
        self.console.grid(sticky="ew", pady=(6, 0))

    def _build_plots(self) -> None:
        import matplotlib

        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        from pyjmpc.plotting.style import STYLE

        with matplotlib.rc_context(STYLE):
            self.figure = Figure(figsize=(7.4, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, self)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")

    def _build_live_controls(self) -> None:
        """Create one slider for each setpoint, load and noise level."""
        for child in self.live_tab.winfo_children():
            child.destroy()
        session = self.session
        labels = session.controller.output_labels

        def slider(text, low, high, value, command):
            row = ttk.Frame(self.live_tab)
            row.grid(sticky="ew", pady=(0, 10))
            row.columnconfigure(0, weight=1)
            ttk.Label(row, text=text).grid(sticky="w")
            number = ttk.Label(row, text=f"{value:.2f}")
            number.grid(row=0, column=1, sticky="e")

            def moved(position):
                step = (high - low) / 400
                chosen = low + step * round((float(position) - low) / step)
                number.configure(text=f"{chosen:.2f}")
                command(chosen)

            scale = ttk.Scale(row, from_=low, to=high, value=value, length=340)
            scale.configure(command=moved)
            scale.grid(row=1, columnspan=2, sticky="ew", pady=(4, 0))

        def assign(array, index):
            def change(value):
                array[index] = value

            return change

        def assign_noise(index):
            def change(value):
                session.noise[index] = 0.0 if value <= -5 else 10**value

            return change

        for i, output in enumerate(session.controller.controlled_outputs):
            span = 3 * max(1.0, abs(session.setpoint[i]))
            name = f"Setpoint of {labels[output]}"
            slider(name, -span, span, session.setpoint[i], assign(session.setpoint, i))
        for i, label in enumerate(session.controller.input_labels):
            slider(f"Load disturbance on {label}", -5, 5, 0, assign(session.load, i))
        for i, label in enumerate(labels):
            slider(f"Noise on {label}, power of 10", -5, 0, -5, assign_noise(i))

    def write(self, message: str) -> None:
        """Show a message in the console."""
        self.console.configure(state="normal")
        self.console.insert("end", message + "\n")
        self.console.see("end")
        self.console.configure(state="disabled")

    def show_setup(self, setup: Setup) -> None:
        """Fill the form with a setup and restart."""
        self.stop()
        self.setup = deepcopy(setup)
        for _, name, _, _ in self.FIELDS:
            value = getattr(setup, name)
            if value is None:
                text = ""
            else:
                text = _format(value) if isinstance(value, list) else f"{value:g}"
            self._entries[name].set(text)
        self.solver.set(setup.solver)
        for name, widget in self.model_text.items():
            widget.delete("1.0", "end")
            widget.insert("1.0", json.dumps(getattr(setup, name)))
        self.write(f"{setup.name}. {setup.notes}")
        self.apply()

    def read_form(self) -> Setup:
        """Return the setup that the form describes."""
        setup = deepcopy(self.setup)
        for label, name, table, kind in self.FIELDS:
            try:
                values = _parse(self._entries[name].get(), table, kind)
            except ValueError as error:
                raise PyjmpcError(f"{label}: {error}") from error
            if isinstance(getattr(Setup("", {}, {}), name), list):
                setattr(setup, name, values)
            elif values:
                setattr(setup, name, values[0])
            elif name in ("soft_weight", "estimator"):
                setattr(setup, name, None)
            else:
                raise PyjmpcError(f"{label} is empty")
        setup.solver = self.solver.get()
        for name, widget in self.model_text.items():
            try:
                setattr(setup, name, json.loads(widget.get("1.0", "end")))
            except json.JSONDecodeError as error:
                raise PyjmpcError(f"The {name} is not valid JSON: {error}") from error
        return setup

    def apply(self) -> None:
        """Rebuild the controller from the form and start again at time zero."""
        try:
            self.setup = self.read_form()
            self.session = InteractiveSession(self.setup)
        except (PyjmpcError, ValueError, TypeError, np.linalg.LinAlgError) as error:
            self.stop()
            self.session = None
            self.figure.clear()
            self.canvas.draw_idle()
            self.write(f"Error: {error}")
            return
        self.write(repr(self.session.controller))
        self._build_live_controls()
        self._build_axes()
        self.canvas.draw_idle()

    def suggest(self) -> None:
        """Propose a sample time and a window for the present model."""
        try:
            description = json.loads(self.model_text["model"].get("1.0", "end"))
            sample_time = suggest_sample_time(description)
        except (PyjmpcError, ValueError, TypeError) as error:
            self.write(f"Error: {error}")
            return
        self._entries["sample_time"].set(f"{sample_time:g}")
        self._entries["window"].set(f"{50 * sample_time:g}")
        self.write(f"Suggested sample time {sample_time:g} s")

    def _build_axes(self) -> None:
        import matplotlib

        from pyjmpc.plotting.style import COLOURS, INK, STYLE

        self.figure.clear()
        controller = self.session.controller
        p, m = controller.model.n_outputs, controller.model.n_inputs
        with matplotlib.rc_context(STYLE):
            axes = self.figure.subplots(p + m, 1, sharex=True, squeeze=False)[:, 0]
            self._lines = []
            for i, panel in enumerate(axes):
                output = i < p
                label = (controller.output_labels + controller.input_labels)[i]
                panel.set_title(label)
                colour = COLOURS[0] if output else COLOURS[2]
                style = "default" if output else "steps-post"
                past = panel.plot([], [], color=colour, ds=style, label="measured")[0]
                future = panel.plot(
                    [], [], color=COLOURS[1], ls="--", ds=style, label="planned"
                )[0]
                goal = panel.plot([], [], color=INK, lw=1, ls=":", ds="steps-post")[0]
                goal.set_label("setpoint" if output else "_")
                self._lines.append((panel, past, future, goal))
            self.figure.legend(
                *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3
            )
            axes[-1].set_xlabel("Time [s]")

    def _redraw(self, sample: Sample) -> None:
        session = self.session
        controller, Ts = session.controller, session.controller.sample_time
        n_past = max(2, int(self.setup.window / Ts))
        history = session.history[-n_past:]
        time = np.array([s.time for s in history])
        ahead = sample.time + Ts * np.arange(1, controller.prediction_horizon + 1)
        p = controller.model.n_outputs
        goals = {int(o): i for i, o in enumerate(controller.controlled_outputs)}
        for i, (panel, past, future, goal) in enumerate(self._lines):
            if i < p:
                data = np.array([s.y[i] for s in history])
                plan = sample.predicted_y[:, i]
                future.set_data(
                    np.append(sample.time, ahead), np.append(sample.y[i], plan)
                )
                if i in goals:
                    values = np.array([s.setpoint[goals[i]] for s in history])
                    goal.set_data(
                        np.append(time, ahead[-1]), np.append(values, values[-1])
                    )
                    plan = np.append(plan, values)
            else:
                data = np.array([s.u[i - p] for s in history])
                plan = sample.planned_u[:, i - p]
                future.set_data(ahead - Ts, plan)
            past.set_data(time, data)
            values = np.append(data, plan)
            low, high = values.min(), values.max()
            margin = 0.12 * (high - low) or 0.5
            panel.set_ylim(low - margin, high + margin)
            panel.set_xlim(sample.time - self.setup.window, ahead[-1])
        self.canvas.draw_idle()

    def step_once(self) -> None:
        """Simulate and show one sample."""
        if self.session is None:
            return
        sample = self.session.step()
        if sample.status < 0:
            self.write(f"t = {sample.time:g} s: {ExitFlag(sample.status).name}")
        self._redraw(sample)

    def toggle(self) -> None:
        """Start or stop the simulation."""
        if self.running:
            self.stop()
        elif self.session is not None:
            self.running = True
            self.start_button.configure(text="Stop")
            self.tabs.select(self.live_tab)
            self._tick()

    def stop(self) -> None:
        """Stop the simulation and keep the data."""
        self.running = False
        self.start_button.configure(text="Start")

    def _tick(self) -> None:
        if self.running:
            self.step_once()
            self.after(40, self._tick)

    def open_setup(self) -> None:
        """Ask for a file and load it."""
        path = filedialog.askopenfilename(filetypes=[("Setup", "*.json")])
        if path:
            try:
                self.show_setup(Setup.load(path))
            except (TypeError, ValueError, OSError) as error:
                messagebox.showerror("pyjmpc", f"Cannot read the setup: {error}")

    def save_setup(self) -> None:
        """Ask for a file and save the form."""
        path = filedialog.asksaveasfilename(defaultextension=".json")
        if path:
            try:
                self.read_form().save(path)
            except PyjmpcError as error:
                messagebox.showerror("pyjmpc", str(error))

    def export_data(self, path: str | None = None) -> None:
        """Write the history to a CSV file."""
        if self.session is None or not self.session.history:
            self.write("Nothing to export yet")
            return
        path = path or filedialog.asksaveasfilename(defaultextension=".csv")
        if not path:
            return
        controller, history = self.session.controller, self.session.history
        labels = ["Time [s]", *controller.output_labels, *controller.input_labels]
        labels += ["QP iterations", "Status"]
        rows = [[s.time, *s.y, *s.u, s.iterations, s.status] for s in history]
        header = ",".join(f'"{label}"' for label in labels)
        np.savetxt(path, rows, delimiter=",", header=header, comments="")
        self.write(f"Wrote {len(rows)} samples to {path}")

    def export_code(self, directory: str | None = None) -> None:
        """Write the controller as C code."""
        from pyjmpc.codegen import generate_code

        if self.session is None:
            return
        directory = directory or filedialog.askdirectory()
        if directory:
            try:
                code = generate_code(self.session.controller)
            except PyjmpcError as error:
                self.write(f"Error: {error}")
                return
            code.write(directory)
            self.write(f"Wrote C code to {directory}: {code.memory}")


def main() -> None:
    """Open the graphical interface."""
    root = tk.Tk()
    Application(root)
    root.mainloop()
