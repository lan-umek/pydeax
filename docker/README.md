# pydeax Docker quick reference

A minimal Docker image for reproducible pydeax runs. The same image can serve
as the CLI runner, a Jupyter sandbox, or a base for further deployment.

## Build

```bash
docker build -t pydeax:latest .
```

## Use cases

### Run a YAML experiment from your machine

```bash
docker run --rm \
  -v "$(pwd)/work:/work" \
  pydeax run /work/experiment.yaml -o /work/results.csv
```

The `work/` directory on your host is mounted as `/work/` inside the container.
Put your experiment YAML and any input CSVs there; results land back on the host.

### Verify against an expected baseline

```bash
docker run --rm \
  -v "$(pwd)/work:/work" \
  pydeax verify /work/experiment.yaml /work/expected_efficiency.csv --tol 1e-6
```

Returns exit code 0 on success, 1 on baseline mismatch — perfect for CI.

### Drop into a Python REPL with pydeax pre-installed

```bash
docker run --rm -it pydeax python
>>> import pydeax
>>> pydeax.ccr([[1.,2.],[2.,4.]], [[1.],[3.]])
```

### Launch a JupyterLab session

```bash
docker run --rm -p 8888:8888 \
  -v "$(pwd):/home/dea/work" \
  pydeax python -m jupyterlab \
    --ip=0.0.0.0 --no-browser --allow-root \
    --NotebookApp.token='' --NotebookApp.password=''
```

Then open `http://localhost:8888/lab` in your browser.

## What's inside

* Python 3.11 slim base
* CBC LP solver (PuLP's default backend)
* pydeax with `[api,report]` extras (Eurostat / OECD / WB loaders + docx/PDF report)
* JupyterLab
* Non-root `dea` user (uid 1000)

GUI tools (`PySide6`) are intentionally **not** installed — desktop apps in
Docker need additional plumbing (X11 forwarding, Wayland, VNC). For the GUI
install pydeax locally (`pip install pydeax[gui]`) and run `python -m pydeax app`.

## Try-in-browser via Binder

The repository also ships a `binder/` directory with `requirements.txt` and
`postBuild`. To launch the example notebook in a hosted JupyterLab without
installing anything, use a Binder badge that points to your fork:

```
https://mybinder.org/v2/gh/<your-user>/pydeax/HEAD?labpath=examples/notebooks/getting_started.ipynb
```
