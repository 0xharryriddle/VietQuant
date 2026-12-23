"""Entry point of a research job's child process: ``python -m vietquant.bot._child MB ARGS...``.

Lowers the child's priority and caps its address space before it runs ``vietquant ARGS...``, so
a study that loads a large tape cannot starve or out-of-memory the trading sessions that share
the container.  ``MB`` of 0 sets no memory limit.  A limit the platform refuses (macOS does not
accept ``RLIMIT_AS``; a sandbox may refuse ``nice``) does not stop the job: the child prints one
``note:`` line per refused limit at the top of its output, which is what the bot shows in the
chat, and runs without it.
"""

from __future__ import annotations

import os
import runpy
import sys


def apply_limits(limit_mb: float) -> list[str]:
    """Lower the priority of this process and cap its address space at ``limit_mb``.

    Returns one sentence per limit the platform refused (empty when both were applied).
    """
    refused: list[str] = []
    try:
        os.nice(10)
    except OSError as exc:
        refused.append(f"priority not lowered ({type(exc).__name__}: {exc})")
    if limit_mb > 0:
        try:
            import resource

            limit = int(limit_mb * 1024 * 1024)
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, ValueError, OSError) as exc:
            refused.append(
                f"memory limit of {limit_mb:g} MB not applied ({type(exc).__name__}: {exc}); "
                "only the container's own limit, if any, bounds this job"
            )
    return refused


def main(argv: list[str]) -> None:
    for sentence in apply_limits(float(argv[0])):
        print(f"note: {sentence}", flush=True)
    sys.argv = ["vietquant", *argv[1:]]
    runpy.run_module("vietquant", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main(sys.argv[1:])
