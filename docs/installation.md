# Installation

`pydeax` runs on **Python 3.10–3.13** and is published on PyPI.

## Basic install

```bash
pip install pydeax
```

This installs the core models, datasets, public-API loaders, statistics module, and matplotlib visualizations. Everything you need to run DEA from a Python script or notebook.

## Optional extras

`pydeax` keeps heavy dependencies optional. Pick the extras you need:

=== "Desktop GUI"

    ```bash
    pip install "pydeax[gui]"
    ```

    Adds **PySide6**. After install, launch with:

    ```bash
    pydeax-app
    ```

=== "Reporting"

    ```bash
    pip install "pydeax[report]"
    ```

    Adds `python-docx`, `reportlab`, `python-pptx` for Word / PDF / PowerPoint exports.

=== "Interactive plots"

    ```bash
    pip install "pydeax[viz]"
    ```

    Adds `plotly` for hover-and-zoom HTML charts.

=== "Extra I/O formats"

    ```bash
    pip install "pydeax[io]"
    ```

    Adds `pyreadstat` (Stata, SAS, SPSS) and `sqlalchemy` (database I/O).

=== "Eurostat helper"

    ```bash
    pip install "pydeax[api]"
    ```

    Adds the upstream `eurostat` Python client (faster than the built-in REST loader for large queries).

=== "Everything"

    ```bash
    pip install "pydeax[all]"
    ```

    All of the above in one go.

## Verify the install

```bash
python -c "import pydeax; print(pydeax.__version__)"
```

If you installed `[gui]`:

```bash
pydeax-app
```

The desktop application should open. Load any built-in dataset (File → Open built-in → e.g. *Charnes 1978*), assign roles, and click **Run**.

## Troubleshooting

??? warning "PySide6 wheels not available for Python 3.14"
    PySide6 currently ships wheels for Python 3.10–3.13. Use `python -m venv` with a 3.13 interpreter if your system Python is newer.

??? warning "CBC solver path on Windows with spaces"
    `pulp`'s bundled CBC binary works out-of-the-box on Windows, even when your install path contains spaces. If you see *"CBC solver not found"*, reinstall `pulp` and ensure no other CBC is shadowed by `PATH`.

??? note "Cross-solver verification needs scipy ≥ 1.10"
    The optional `cross_validation/` harness uses scipy HiGHS. It comes with the base install but requires scipy 1.10 or newer.

??? note "R Benchmarking cross-validation"
    Optional. Requires an R installation with the `Benchmarking` package, plus `rpy2` on the Python side. Used only by maintainers; not needed for normal use.

## Development install

For contributing or running the full verification harness:

```bash
git clone https://github.com/lan-umek/pydeax
cd pydeax
pip install -e ".[all,dev]"
pytest -v
python verification/build_baselines.py
python verification/check_invariants.py
```
