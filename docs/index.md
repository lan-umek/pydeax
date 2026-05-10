# pydeax

**Comprehensive Data Envelopment Analysis for Python — verified, with a desktop GUI.**

`pydeax` is a one-stop toolkit for DEA: 49+ models, 13 bundled datasets, live API loaders for OECD / Eurostat / World Bank / IMF / WHO / ILO / FAO / ECB / SURS, a polished PySide6 desktop application, multi-format reporting (Word / PDF / PowerPoint / LaTeX / Markdown / Excel / interactive HTML), and a four-layer verification harness with 1200+ tests.

[Get started in 5 minutes →](quickstart.md){ .md-button .md-button--primary }
[Install →](installation.md){ .md-button }
[Browse models →](models.md){ .md-button }

---

## Why pydeax?

- **Comprehensive model library.** Radial (CCR, BCC, NIRS, NDRS, FDH), non-radial (SBM, additive, DDF, Russell, ERM), super- and cross-efficiency, weight restrictions, partial frontiers (order-m, order-α, conditional), inverse, centralized resource allocation, common set of weights, fuzzy / stochastic / imprecise, panel / Malmquist / Hicks–Moorsteen / Färe–Primont / dynamic SBM, two- and three-stage network DEA, undesirable outputs, negative-data variants — all with a consistent API.
- **Verified.** Every model is exercised by **557 golden baselines**, **17 mathematical invariants**, **cross-solver consistency** against scipy HiGHS and R's *Benchmarking*, and **exact replication** of published values from Charnes (1978), Banker (1984), Sherman & Gold (1985). See the [Verification](verification/overview.md) section.
- **Desktop GUI.** A PySide6 application that loads data, assigns variable roles, runs any model, plots results, computes statistics, and exports a polished multi-section report — without writing a line of code.
- **Reproducible.** YAML experiment files capture an entire DEA run and replay deterministically. Results carry a hash that ties them back to the input data and configuration.
- **Open data first-class.** Built-in loaders for the major public statistical APIs, so you can go from "I have a hypothesis about EU productivity" to a frontier plot in minutes.

---

## A 30-second taste

```python
from pydeax.datasets import load_charnes1978
from pydeax.models import ccr

df = load_charnes1978()
res = ccr(
    inputs=df[["x1", "x2"]].values,
    outputs=df[["y1", "y2"]].values,
    names=df["dmu"].tolist(),
    orientation="input",
)
print(res.summary())
```

```
DMU        eff     status
P1         1.000   efficient
P2         1.000   efficient
P3         1.000   efficient
P4         0.857   inefficient
P5         1.000   efficient
P6         0.857   inefficient
```

For a guided tour through the GUI, see [GUI tour](gui-tour.md).

---

## Cite

If you use `pydeax` in academic work, please cite it via the [`CITATION.cff`](https://github.com/lan-umek/pydeax/blob/main/CITATION.cff) at the project root, or:

```bibtex
@software{umek_pydeax_2026,
  author  = {Umek, Lan},
  title   = {pydeax: Comprehensive Data Envelopment Analysis for Python},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/lan-umek/pydeax},
}
```
