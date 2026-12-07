"""The ``vietquant`` command-line interface."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Run one ``vietquant`` command (the console script).

    The commands are part of the top layer.  When a profile switches that layer off
    (:mod:`vietquant.layers`), ``vietquant layers`` still runs and every other command exits 2.
    """
    from vietquant import layers

    shell = layers.layer_of("vietquant.cli.main")
    if not layers.is_off(shell.id):
        from vietquant.cli.main import main as run

        return run(argv)

    import argparse

    from vietquant.cli.layers import add_layers_parser, run_layers_command

    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] != "layers":
        top = layers.profile().top_layer
        print(
            f"vietquant: error: the command line is part of layer {shell.id!r}, which is "
            f"switched off (top layer is {top!r}); only 'vietquant layers' runs with this "
            "profile",
            file=sys.stderr,
        )
        return 2
    parser = argparse.ArgumentParser(prog="vietquant")
    add_layers_parser(parser.add_subparsers(dest="command"))
    return run_layers_command(parser.parse_args(args))
