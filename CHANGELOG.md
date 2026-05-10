# Changelog

All notable changes to pydeax will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Four-layer verification harness** (`verification/` + `cross_validation/`):
  - V1: 557 golden-baseline regression tests (1e-9 tolerance)
  - V2: 17 mathematical invariants on every dataset (204 cases)
  - V3: cross-solver consistency vs scipy HiGHS (IPM/DS) and R Benchmarking
  - V4: exact replication of published values from Charnes-Cooper-Rhodes
        1978, Banker-Charnes-Cooper 1984, Sherman-Gold 1985
- **AI advisors** (`pydeax.ai`): `suggest_model`, `explain_peer`,
  `describe_dataset`, `generate_yaml` via OpenAI-compatible APIs.
- **Industry templates** (`pydeax.templates`): 6 pre-configured recipes
  (banking, hospital, university, utilities, government, insurance).
- **Multi-format reports**: docx / pdf / pptx / html / md / md-github /
  LaTeX (article + booktabs) / xlsx.
- **Plotly interactive visualisations**: 3D frontiers, peer networks,
  Malmquist animations, two-stage Sankey, slack waterfalls.
- **GUI improvements**: dark mode, drag-and-drop CSVs, project save/load
  (`.pydeax-project`), recent files menu, AI menu items.
- **49+ models registered** in the experiment YAML registry; full list in
  the README.
- 13 academic datasets bundled (Charnes 1978/1981, Banker 1984,
  Sherman-Gold 1985, hospitals, universities, airlines, insurance,
  electricity, farms, banks, countries_eu, panel_hospitals).
- Live API loaders for 9 sources (OECD, Eurostat, World Bank, IMF, WHO,
  ILO, FAO, ECB, SURS).

### Fixed
- **#100**: `csw_max_min` and `csw_aggregate` returning efficiency > 1
  on poorly-scaled datasets. Root cause: LP solver tolerance becoming
  significant when weights are at the `eps=1e-6` lower bound. Fix:
  solve the LP in column-rescaled space (units-invariant trick) and
  back-transform weights. As a side benefit, `csw_max_min` now finds
  feasible solutions on `sherman_gold_1985`.
- **#103**: CCR/BCC/NIRS/NDRS scale-invariance breaking at extreme input
  scaling (k=100). Same root cause as #100; same fix applied to all
  radial models. After this fix CCR efficiency is invariant to input
  scaling at any factor with relative diff = 0 to LP-solver precision.
- **#92**: LaTeX report escaping for `#`, `%`, `_`, `&` in cell values,
  column headers, captions, references, and section titles.
- **#80–#84**: super-SBM output orientation, experiment registry kwargs
  filtering, super-SBM NaN/Inf input validation, CBC solver Windows
  path with spaces, Advanced/Save YAML role-name plurals.

## [0.1.0] -- initial alpha release (planned)

First public release. See README for the full feature set.
