# Changelog

The full project changelog is maintained at [`CHANGELOG.md`](https://github.com/lan-umek/pydeax/blob/main/CHANGELOG.md) in the repository root. The most relevant entries:

## [0.1.0] — 2026-05-?? — first public release

### Added
- 49+ DEA models across radial, non-radial, super-/cross-efficiency, partial frontiers, network, productivity, fuzzy / stochastic / imprecise, inverse, centralized planning, common set of weights, post-DEA statistics.
- 13 bundled datasets (Charnes 1978/1981, Banker 1984, Sherman–Gold 1985, plus 8 realistic synthetic and EU snapshot).
- Live API loaders for OECD, Eurostat, World Bank, IMF, WHO, ILO, FAO, ECB, SURS, OWID.
- PySide6 desktop application with 8 tabs (Data, Roles, Preprocess, Models, Plots, Statistics, AI outputs, Report) and View → Appearance customisation.
- Multi-format reports: Word, PDF, PowerPoint, interactive HTML, Markdown (plain + GitHub-flavoured), LaTeX (plain + paper-ready booktabs), Excel.
- AI advisors (suggest model, describe dataset, explain DMU, generate YAML, executive summary) wired through any OpenAI-compatible endpoint.
- YAML experiment files for reproducible runs.
- Four-layer verification harness: 557 golden baselines (V1), 17 mathematical invariants × 420 cases (V2), cross-solver consistency vs scipy HiGHS and R *Benchmarking* (V3), exact replication of 8 published values (V4).

### Fixed
- CSW max-min and aggregate models now scale-invariant via column rescaling LP solve (#100).
- Radial models stable at extreme input scaling (×100, ×1/100) (#103).

See the GitHub repo for the live, complete log.
