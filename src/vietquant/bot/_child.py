"""Entry point of a research job's child process: ``python -m vietquant.bot._child MB ARGS...``.

Lowers the child's priority and caps its address space before it runs ``vietquant ARGS...``, so
a study that loads a large tape cannot starve or out-of-memory the trading sessions that share
the container.  ``MB`` of 0 sets no memory limit.
"""

from __future__ import annotations

import os
import runpy
import sys


def apply_limits(limit_mb: float) -> None:
    """Lower the priority of this process and cap its address space at ``limit_mb``."""
    os.nice(10)
    if limit_mb > 0:
        try:
            import resource

            limit = int(limit_mb * 1024 * 1024)
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, ValueError, OSError):
            pass  # a platform without RLIMIT_AS: the container's own limit still holds


def main(argv: list[str]) -> None:
    apply_limits(float(argv[0]))
    sys.argv = ["vietquant", *argv[1:]]
    runpy.run_module("vietquant", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main(sys.argv[1:])
