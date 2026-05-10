# Contributing to pydeax

Thanks for your interest in pydeax! Contributions of all kinds are
welcome — bug reports, new models, GUI improvements, documentation,
case studies, and benchmark datasets.

## Quick start for contributors

```bash
git clone https://github.com/lan-umek/pydeax.git
cd pydeax
python -m venv .venv && source .venv/bin/activate   # or .\.venv\Scripts\activate on Windows
pip install -e ".[all,dev]"
pytest -q                                            # should be fully green
```

## How to add a new DEA model

1. Implement the model in `src/pydeax/models/<name>.py`. Mirror the
   signature of an existing model (e.g. `ccr`); return a `DEAResult`.
2. Export it from `src/pydeax/__init__.py`.
3. Register it in the experiment registry
   (`src/pydeax/experiment.py::_model_registry`).
4. Add at least one unit test in `tests/test_<area>.py`.
5. Add the spec to `verification/model_matrix.py` so V1 baselines
   regenerate automatically.
6. (Recommended) add a mathematical invariant in
   `verification/invariants.py` — a theorem the model must satisfy.

The 4-layer verification harness will then exercise the new model
on every shipped dataset.

## Code style

* Python ≥ 3.10 syntax.
* PEP 8; we use [`ruff`](https://docs.astral.sh/ruff/) for both
  linting and formatting (`ruff check` and `ruff format`).
* Type hints on public functions.
* Docstrings: numpydoc-style, with at least a one-line summary and
  a literature reference for non-trivial algorithms.
* Keep imports sorted (`ruff check --select I --fix`).

## Tests

* Every public function gets at least one unit test.
* For new models, also add (a) a baseline entry, (b) one invariant,
  (c) optionally a published-paper fixture if the model has a famous
  benchmark dataset.
* Running `pytest tests/test_baseline_matrix.py` after a model change
  may flag a numerical drift -- that's expected if you intentionally
  changed behaviour. Regenerate with
  `python verification/build_baselines.py --models <new>` and commit
  the diff.

## Reporting issues

Please use the [issue templates](.github/ISSUE_TEMPLATE/) and include:
* Python and pydeax versions
* a minimal reproducible example
* the full traceback if applicable
* the dataset shape (n DMUs × m inputs × s outputs) and whether it has
  negatives, panel structure, intermediate columns, etc.

## Pull request checklist

- [ ] All existing tests still pass (`pytest`)
- [ ] New code has unit tests
- [ ] New model has a verification matrix entry
- [ ] Docstrings include a literature reference
- [ ] `ruff check` and `ruff format` are clean
- [ ] CHANGELOG.md updated under "Unreleased"

## Academic citations

If your contribution is based on a paper, please cite it in the
docstring and add a `references` entry in `CITATION.cff`. We track
the academic provenance of every model carefully so users can trust
the implementation.

## Code of conduct

Be kind. Assume good faith. We're all here to make DEA more
accessible.
