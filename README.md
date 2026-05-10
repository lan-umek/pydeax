<div align="center">

<img src="docs/assets/logo.svg" alt="pydeax" width="320"/>

**Data Envelopment Analysis for Python — comprehensive, verified, with a desktop GUI.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-passing-brightgreen.svg)](#verification)
[![Verification](https://img.shields.io/badge/verification-4--layer-success.svg)](verification/README.md)
[![Tests](https://img.shields.io/badge/tests-1224%20passing-brightgreen.svg)](tests/)
[![Code style](https://img.shields.io/badge/style-PEP%208-007ec6.svg)](https://peps.python.org/pep-0008/)
[![DEA models](https://img.shields.io/badge/DEA%20models-49%2B-orange.svg)](#models)

[Quickstart](#quickstart) ·
[Models](#models) ·
[GUI](#desktop-gui) ·
[Verification](#verification) ·
[Documentation](docs/) ·
[Slovensko 🇸🇮](README.sl.md)

</div>

---

## Why pydeax?

**pydeax** is a from-scratch Python implementation of **49+ DEA models** —
from classic CCR/BCC to game cross-efficiency, dynamic SBM, and Simar-Wilson
bootstrap — bundled with **13 ready-to-use academic datasets**, a **PySide6
desktop application** for non-programmers, and a **four-layer verification
harness** that confirms every shipped model matches published values from
peer-reviewed papers.

```python
from pydeax import ccr, bcc
from pydeax.datasets import load_charnes1978

df = load_charnes1978()
res = ccr(df[["x1_capital","x2_labour"]], df[["y1_output"]],
            orientation="input")

print(res.efficiency)       # array([0.857, 0.632, 1.000, ...])
print(res.peers(dmu=0))     # which efficient DMUs to learn from
```

---

## Quickstart

```bash
pip install pydeax                         # core library
pip install "pydeax[all]"                  # core + GUI + I/O + viz
pip install "pydeax[all,dev]"              # everything + dev tools

pydeax-app                                  # launch the desktop app
```

Or from source:

```bash
git clone https://github.com/lan-umek/pydeax.git
cd pydeax
pip install -e ".[all,dev]"
pytest                                      # run the test suite
```

---

## Models

49+ DEA models, all callable from one consistent Python API. The bundled
**experiment registry** also runs them from declarative YAML files for
reproducible studies.

<table>
<tr><th>Family</th><th>Models</th></tr>
<tr><td><b>Radial</b></td>
    <td>CCR, BCC, NIRS, NDRS, FDH</td></tr>
<tr><td><b>Non-radial</b></td>
    <td>Additive, SBM, DDF, Russell, ERM</td></tr>
<tr><td><b>Negative-data</b></td>
    <td>RDM, Modified SBM</td></tr>
<tr><td><b>Super-efficiency</b></td>
    <td>Andersen-Petersen, super-SBM, super-eff</td></tr>
<tr><td><b>Cross-efficiency</b></td>
    <td>Sexton, Game CE (Liang-Wu-Cook-Zhu)</td></tr>
<tr><td><b>Common Set of Weights</b></td>
    <td>Roll-Cook-Golany aggregate / max-min / compromise, Liu-Peng</td></tr>
<tr><td><b>Partial frontiers</b></td>
    <td>order-m, order-α, conditional</td></tr>
<tr><td><b>Restrictions</b></td>
    <td>weight, cone-ratio, dual frontier, categorical (Banker-Morey)</td></tr>
<tr><td><b>Productivity / panel</b></td>
    <td>Malmquist, Hicks-Moorsteen, Färe-Primont, window analysis,
        dynamic DEA, dynamic SBM (Tone-Tsutsui carry-overs)</td></tr>
<tr><td><b>Network / multi-stage</b></td>
    <td>Two-stage relational, three-stage Fried, Network SBM</td></tr>
<tr><td><b>Stochastic / fuzzy / imprecise</b></td>
    <td>Simar-Wilson bootstrap, fuzzy α-cut, chance-constrained,
        imprecise DEA (Cooper-Park-Yu)</td></tr>
<tr><td><b>Inverse / planning</b></td>
    <td>Inverse DEA (Wei et al., Hadi-Vencheh), centralized RA,
        goal programming (Athanassopoulos)</td></tr>
<tr><td><b>Hypothesis tests</b></td>
    <td>Banker RTS test, Simar-Wilson RTS, Banker group, K-S, Mann-Whitney,
        Li density</td></tr>
<tr><td><b>Post-DEA</b></td>
    <td>Truncated regression, peer influence, SHAP-style XAI,
        Benefit-of-the-Doubt composites, IPW / DR causal</td></tr>
</table>

---

## Bundled datasets

13 academically-cited datasets ship with the package. Loaders return
pandas `DataFrame` ready for analysis:

| Loader | DMUs | What | Reference |
|---|---|---|---|
| `load_charnes1978` | 6 | Original CCR example | Charnes-Cooper-Rhodes 1978 |
| `load_charnes1981` | 12 | PFT vs NFT schools | Charnes-Cooper-Rhodes 1981 |
| `load_banker1984` | 10 | Textbook BCC example | Banker-Charnes-Cooper 1984 |
| `load_sherman_gold_1985` | 14 | Bank branches | Sherman-Gold 1985 |
| `load_hospitals` | 16 | Hospitals | synthetic, realistic |
| `load_universities` | 16 | Universities | synthetic, realistic |
| `load_airlines` | 15 | Airlines | synthetic, realistic |
| `load_insurance` | 16 | Insurance companies | synthetic, realistic |
| `load_electricity` | 15 | Utilities (with CO₂) | synthetic, realistic |
| `load_farms` | 16 | Farms | synthetic, realistic |
| `load_banks` | 12 | Two-stage banks | synthetic |
| `load_countries_eu` | 27 | EU countries snapshot | curated 2022 |
| `load_panel_hospitals` | 12×4 | Hospitals 2020-2023 | panel for Malmquist |

Plus live API loaders for **OECD, Eurostat, World Bank, IMF, WHO, ILO,
FAO, ECB, SURS** (Slovenian statistics).

---

## Desktop GUI

Built with **PySide6**, the GUI lets users without a Python background
do full DEA workflows: load data, assign roles, pick a model, see
results, plots, and reports.

Tabs include:
- **Data** — load CSV/Excel/built-in/external API; preview & assign roles
- **Preprocessing** — handle negatives, normalise, impute missings
- **DEA** — pick a model from 49+, run, get efficiency/slacks/lambdas
- **Plots** — Matplotlib + Plotly interactive frontiers, peer networks,
  Malmquist animations, two-stage Sankey, slack waterfalls
- **Statistics** — correlations, two-sample tests, regressions on efficiency
- **Report** — multi-format export: docx, html, pdf, pptx, md, LaTeX, xlsx
- **Templates** — six pre-configured industry recipes (banking, hospital,
  university, utilities, government, insurance)

The app supports **dark mode**, **drag-and-drop CSVs**, **project
save/load (`.pydeax-project`)**, **recent files**, and **AI assistance**
(suggest model, explain peer, describe dataset, generate experiment YAML)
via any OpenAI-compatible API.

```bash
pydeax-app
```

---

## Verification

We do not ask you to trust pydeax. We **prove** it.

<div align="center">
<img src="docs/assets/verification_status.svg" alt="Verification status" width="720"/>
</div>


| Layer | What it proves | Coverage | Status |
|---|---|---|---|
| **V1 — Golden baselines** | regression: today's outputs match yesterday's bit-for-bit | **557 combinations** (model × dataset × params) | ✓ all pass at 1e-9 |
| **V2 — Mathematical invariants** | 17 published DEA theorems (CCR≤BCC, super-eff≥1, scale invariance, …) hold | **204 cases** (12 datasets × 17 invariants) | ✓ all pass |
| **V3 — Cross-solver consistency** | 4 independent LP back-ends (PuLP+CBC, scipy HiGHS-IPM/DS, R Benchmarking) agree | **104 comparisons** | ✓ all pass |
| **V4 — Published-paper replication** | exact efficiency vectors from Charnes-Cooper-Rhodes 1978, Banker 1984, Sherman-Gold 1985 | 8 tests, includes exact rationals (6/7, 12/19, 5/6, 5/7, 1/3) | ✓ all pass |
| **Total** | | **~1224 tests** | ✓ green |

See [`verification/README.md`](verification/README.md) and
[`cross_validation/NOTES.md`](cross_validation/NOTES.md) for the full
methodology and an [agreement matrix HTML report](cross_validation/agreement_matrix.html)
that visualises pydeax's agreement with each reference solver on every
shipped dataset.

---

## How pydeax compares

| Feature | pydeax | R Benchmarking | R deaR | pyDEA | MaxDEA Pro |
|---|---|---|---|---|---|
| Open source | ✅ MIT | ✅ GPL | ✅ GPL | ✅ AGPL | ❌ Commercial |
| Python-native API | ✅ | ❌ | ❌ | ✅ | ❌ |
| Standalone GUI | ✅ PySide6 | ❌ | ❌ | ⚠️ Tkinter, unmaintained | ✅ Windows only |
| Models bundled | **49+** | ~25 | ~30 | ~10 | ~40 |
| YAML-driven experiments | ✅ | ❌ | ❌ | ⚠️ via .prm | ❌ |
| AI advisors (LLM) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Public-API data loaders | ✅ 9 sources | ❌ | ❌ | ❌ | ❌ |
| Multi-format reports | ✅ docx/pdf/pptx/html/md/tex | ❌ | ⚠️ html | ⚠️ html/csv | ✅ docx/xlsx |
| Cross-validated against others | ✅ 4-pillar | n/a | n/a | n/a | n/a |
| Modern PuLP API | ✅ | n/a | n/a | ❌ broken | n/a |

---

## Project structure

```
src/pydeax/
├── models/        49+ DEA implementations
├── viz/           matplotlib + plotly visualisations
├── datasets/      13 bundled academic datasets
├── sources/       9 live API loaders (OECD, Eurostat, …)
├── stats/         post-DEA stats, hypothesis tests, anomaly detection
├── ml/            DEA-trees, peer embedding, clustering
├── xai/           SHAP, counterfactuals, peer influence
├── causal/        DiD, PSM, IPW, doubly robust
├── composite/     Benefit-of-the-Doubt indicators
├── scenario/      what-if analysis + reproducibility hashing
├── ai/            LLM advisors (OpenAI-compatible)
├── report/        multi-format export
├── templates/     6 industry recipes
└── app/           PySide6 desktop application

verification/      4-layer verification harness (V1+V2)
cross_validation/  V3 cross-solver and R Benchmarking
tests/             1224+ pytest tests
examples/          standalone usage scripts
docs/              documentation
```

---

## Citation

If you use pydeax in academic work, please cite:

```bibtex
@software{pydeax2026,
  author       = {Umek, Lan},
  title        = {pydeax: Data Envelopment Analysis for Python},
  year         = {2026},
  url          = {https://github.com/lan-umek/pydeax},
  note         = {Verified against R Benchmarking and published papers}
}
```

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.

---

## Contributing

Contributions are welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md) for
guidelines. The project is structured to make it easy to add new models:
write the model, register it in the experiment registry, add a few
invariants, and the verification harness picks it up automatically.

---

## License

MIT — see [LICENSE](LICENSE).

Built at the **University of Ljubljana, Faculty of Public Administration**.
