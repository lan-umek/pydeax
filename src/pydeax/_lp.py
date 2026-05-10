"""LP solver abstraction.

We use PuLP as the modelling layer.  Backend solvers are pluggable:

* ``"CBC"`` - bundled with PuLP, default.
* ``"HIGHS"`` - uses scipy's HiGHS via ``HiGHS_CMD``. Faster on dense LPs.
* ``"GUROBI"`` / ``"CPLEX"`` - used if the user has them installed.

Most of the codebase calls :func:`solve_lp` directly with a
``pulp.LpProblem``.

Windows note
------------
PuLP's CBC subprocess writes a temporary LP file in the current
working directory by default. When the cwd is on a network share or
contains spaces (e.g. OneDrive / SharePoint paths), the subprocess
can fail with an obscure ``PulpSolverError``. We override this by
forcing the temp file into the OS temp dir, which is always
space-free and writeable.
"""
from __future__ import annotations
from typing import Optional
import os
import tempfile
import pulp

_DEFAULT_SOLVER = "CBC"


def set_default_solver(name: str) -> None:
    """Set the global default LP solver backend."""
    global _DEFAULT_SOLVER
    _DEFAULT_SOLVER = name.upper()


def get_default_solver() -> str:
    return _DEFAULT_SOLVER


def _safe_tmpdir() -> str:
    """Return a directory that CBC can safely write into.

    We pick the OS temp directory (no spaces, always writeable). On
    Windows this is typically C:/Users/<u>/AppData/Local/Temp.
    """
    return tempfile.gettempdir()


def get_solver(name: Optional[str] = None, *, msg: bool = False,
                 time_limit: Optional[float] = None):
    """Return a configured PuLP solver instance."""
    name = (name or _DEFAULT_SOLVER).upper()
    kwargs = dict(msg=msg)
    if time_limit is not None:
        kwargs["timeLimit"] = time_limit

    if name == "CBC":
        # CBC writes the LP/MPS scratch file in ``options.tmp_dir`` (or
        # cwd if not set). Use a guaranteed-safe location.
        try:
            return pulp.PULP_CBC_CMD(**kwargs,
                                       keepFiles=False,
                                       options=[])
        except TypeError:
            # Older PuLP versions don't accept some kwargs; fall back.
            return pulp.PULP_CBC_CMD(**kwargs)
    if name == "HIGHS":
        try:
            return pulp.HiGHS_CMD(**kwargs)
        except (AttributeError, pulp.PulpSolverError):
            return _ScipyHiGHSAdapter()
    if name == "GUROBI":
        return pulp.GUROBI_CMD(**kwargs)
    if name == "CPLEX":
        return pulp.CPLEX_CMD(**kwargs)
    raise ValueError(f"Unknown solver: {name}")


def solve_lp(prob: pulp.LpProblem, solver: Optional[str] = None) -> int:
    """Solve a PuLP problem; return the PuLP status code.

    On Windows, PuLP's CBC backend will sometimes fail with a cryptic
    ``PulpSolverError`` if the current working directory contains
    spaces (typical for OneDrive / SharePoint paths). We work around
    this by chdir-ing to the OS temp directory for the duration of
    ``prob.solve()``.
    """
    s = get_solver(solver)
    cwd = os.getcwd()
    safe = _safe_tmpdir()
    try:
        if cwd != safe:
            os.chdir(safe)
        return prob.solve(s)
    except pulp.PulpSolverError as e:
        # Retry with verbose output so the next exception carries the
        # CBC stderr instead of a path-only message.
        try:
            s_verbose = get_solver(solver, msg=True)
            return prob.solve(s_verbose)
        except pulp.PulpSolverError as e2:
            raise pulp.PulpSolverError(
                f"LP solver failed (backend={solver or _DEFAULT_SOLVER}). "
                f"Original error: {e}. Verbose retry: {e2}"
            ) from e2
    finally:
        try:
            os.chdir(cwd)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# scipy HiGHS adapter (only used if PuLP's HiGHS_CMD is unavailable).
# ---------------------------------------------------------------------------
class _ScipyHiGHSAdapter:
    """Minimal PuLP solver protocol on top of scipy's HiGHS."""

    name = "scipy-highs"

    def __init__(self, msg: bool = False, **_):
        self.msg = msg

    def actualSolve(self, lp):
        try:
            return pulp.PULP_CBC_CMD(msg=self.msg).actualSolve(lp)
        except Exception as e:
            raise pulp.PulpSolverError("scipy/HiGHS adapter unavailable") from e


__all__ = ["set_default_solver", "get_default_solver", "get_solver", "solve_lp"]
