"""CLI entry point: ``python -m pydeax``.

Subcommands:

* ``app``      - launch the PySide6 desktop app (delegates to pydeax.app)
* ``run``      - run a YAML/JSON experiment file
* ``verify``   - run an experiment and verify against an expected CSV
* ``version``  - print pydeax version
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path


def _cmd_run(args):
    from .experiment import Experiment
    p = Path(args.experiment_file)
    if not p.exists():
        print(f"experiment file not found: {p}", file=sys.stderr)
        return 2
    if p.suffix.lower() in (".yaml", ".yml"):
        exp = Experiment.from_yaml(str(p))
    elif p.suffix.lower() == ".json":
        exp = Experiment.from_json(str(p))
    else:
        print(f"unsupported file extension: {p.suffix} (need .yaml or .json)",
              file=sys.stderr)
        return 2
    print(f"[pydeax] running '{exp.name}'")
    res = exp.run()
    print(f"[pydeax] summary: {json.dumps(res.summary, indent=2, default=str)}")
    print(f"[pydeax] data hash:   {res.data_hash[:16]}...")
    print(f"[pydeax] config hash: {res.config_hash[:16]}...")
    out = exp.save(args.output) if args.output else exp.save()
    print(f"[pydeax] results saved to: {out}")
    return 0


def _cmd_verify(args):
    from .experiment import Experiment
    p = Path(args.experiment_file)
    exp = (Experiment.from_yaml(str(p)) if p.suffix.lower() in (".yaml", ".yml")
           else Experiment.from_json(str(p)))
    exp.run()
    cmp = exp.verify_against(args.expected, atol=args.tol)
    print(f"[pydeax] verify result: {cmp}")
    return 0 if cmp["passed"] else 1


def _cmd_version(args):
    from . import __version__
    print(f"pydeax {__version__}")
    return 0


def _cmd_app(args):
    from .app.main import main as _app_main
    _app_main()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="pydeax",
        description="pydeax - Data Envelopment Analysis toolkit")
    sub = p.add_subparsers(dest="command")

    sp_run = sub.add_parser("run", help="run a YAML/JSON experiment file")
    sp_run.add_argument("experiment_file")
    sp_run.add_argument("-o", "--output", help="override output path")
    sp_run.set_defaults(func=_cmd_run)

    sp_ver = sub.add_parser("verify",
                              help="run an experiment and verify against an expected CSV")
    sp_ver.add_argument("experiment_file")
    sp_ver.add_argument("expected", help="path to expected_efficiency CSV")
    sp_ver.add_argument("--tol", type=float, default=1e-6,
                         help="absolute tolerance (default 1e-6)")
    sp_ver.set_defaults(func=_cmd_verify)

    sp_v = sub.add_parser("version", help="print pydeax version")
    sp_v.set_defaults(func=_cmd_version)

    sp_app = sub.add_parser("app", help="launch the PySide6 desktop app")
    sp_app.set_defaults(func=_cmd_app)

    args = p.parse_args(argv)
    if args.command is None:
        p.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
