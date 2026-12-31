# pyjmpc

[![PyPI](https://img.shields.io/pypi/v/pyjmpc)](https://pypi.org/project/pyjmpc/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25822375.svg)](https://doi.org/10.5281/zenodo.25822375)

Model predictive control in Python. This is a port of the
[jMPC Toolbox](https://github.com/jonathancurrie/jMPC) 3.22 by Jonathan Currie
(commit `756b9db`), which runs in MATLAB on Windows. The port is independent: it is not
maintained or endorsed by the author of jMPC.

What it does:

- linear MPC with move blocking, soft output limits, look ahead, measured disturbances,
  unmeasured and uncontrolled outputs, dead time and a Kalman gain;
- simulation with linear and nonlinear plants;
- quadratic programming solvers of Wright, Mehrotra and Hildreth, in Python and in C;
- generation of C99 code with static memory for microcontrollers, with a self test and a
  processor in the loop programme;
- block diagrams that replace the Simulink library, plots and animations;
- a graphical interface for interactive tuning;
- all 22 script examples of jMPC, and fast charging of a lithium-ion cell as a case study.

## Installation

```bash
pip install "pyjmpc[plot]"
```

For development, from a copy of the repository:

```bash
conda env create -f environment.yml && conda activate pyjmpc
# or, with an existing Python 3.10 or later
pip install -e ".[dev]"
```

`gcc` is needed for the compiled solvers and controllers, and Tk for the interface
(`sudo apt install gcc python3-tk` if you use the Python of Ubuntu).

If the text of the interface looks coarse in conda on Linux, its Tk was built without smooth
fonts. This replaces it:

```bash
conda install -c conda-forge "tk=*=xft*"
```

## First steps

```python
import numpy as np
import pyjmpc as jmpc
from pyjmpc.plotting import plot_result

model = jmpc.TransferFunction([2], [0.7, 0.2, 1]).to_discrete(sample_time=0.1)
controller = jmpc.ModelPredictiveController(
    model,
    prediction_horizon=8,
    control_horizon=[4, 2, 2],
    input_weights=[0.5],
    output_weights=[0.5],
    constraints=jmpc.Constraints(inputs=[[-np.inf, np.inf, 0.2]], outputs=[[-np.inf, 2]]),
    estimator_gain=model.kalman_gain(),
)
result = jmpc.Simulation(controller, model, n_samples=200, setpoint=1.0).solve()
plot_result(controller, result).savefig("siso.png")
```

```bash
python -m pyjmpc.examples                               # list of the examples
python -m pyjmpc.examples nonlinear/inverted-pendulum   # run one of them
pyjmpc-gui                                              # graphical interface
pytest                                                  # tests
```

Indices of inputs and outputs start at zero, as usual in Python. In jMPC they start at one.

## Validation

`tests/test_reference.py` repeats the ten closed loop simulations with which jMPC tests its
own installation. The largest difference of the plant output from the stored MATLAB results
is below 1e-8 for the eight cases with a linear plant. It is 6e-6 for the inverted
pendulum and 4e-3 K for the stirred tank reactor, whose plants are integrated by another
solver than in MATLAB. The number of solver iterations is the same in all ten cases.

The [manual] describes all functions, and the [textbook] the theory behind them. Both folders
contain the LaTeX sources.

## Limits

- True nonlinear MPC, which is disabled in jMPC 3.22, is not included. The case study uses
  acados for it (`pyjmpc.battery.acados_controller`).
- The generated code was tested on a PC only, not on a microcontroller.
- The block diagrams run at one sample time.

## Citation

Please cite pyjmpc with the DOI [10.5281/zenodo.25822375](https://doi.org/10.5281/zenodo.25822375),
which always leads to the latest version. `CITATION.cff` holds the full data. Please cite the
[jMPC Toolbox](https://github.com/jonathancurrie/jMPC) too, on which it is based.

## Development

The port, its tests and its documentation were developed with the assistance of an AI model
(Claude, Anthropic).

## Licence

The code is under the BSD 3-Clause licence, like jMPC, see [LICENSE]. The manual and the
textbook in `docs` are under [CC BY 4.0], except for their code, which is under the BSD
3-Clause licence too.

[manual]: https://github.com/iput-kcCoding/pyjmpc/blob/main/docs/manual/pyjmpc-manual.pdf
[textbook]: https://github.com/iput-kcCoding/pyjmpc/blob/main/docs/textbook/jmpc-textbook.pdf
[LICENSE]: https://github.com/iput-kcCoding/pyjmpc/blob/main/LICENSE
[CC BY 4.0]: https://github.com/iput-kcCoding/pyjmpc/blob/main/docs/LICENSE
