from __future__ import annotations

import argparse

from pyjmpc.examples import EXAMPLES


def main() -> None:
    """List the examples, or run one and show or save its plot."""
    parser = argparse.ArgumentParser(prog="python -m pyjmpc.examples")
    parser.add_argument("name", nargs="?", choices=list(EXAMPLES), metavar="name")
    parser.add_argument("--mode", default="python", choices=["python", "compiled"])
    parser.add_argument("--detail", action="store_true", help="show all signals")
    parser.add_argument("--save", metavar="FILE", help="save the plot instead")
    arguments = parser.parse_args()
    if arguments.name is None:
        print("\n".join(EXAMPLES))
        return
    from pyjmpc.plotting import plot_result

    simulation = EXAMPLES[arguments.name]()
    print(simulation.controller)
    result = simulation.solve(arguments.mode)
    for name, value in result.summary().items():
        print(f"{name}: {value:.4g}")
    figure = plot_result(simulation.controller, result, detail=arguments.detail)
    if arguments.save:
        figure.savefig(arguments.save, dpi=150)
    else:
        import matplotlib.pyplot as plt

        plt.show()


main()
