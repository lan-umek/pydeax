# Bundled datasets

13 ready-to-use datasets ship with `pydeax`. Eight come from the founding DEA literature; four are realistic synthetic problems sized for teaching; one is a current EU snapshot.

## Classic literature

| Loader | DMUs | Inputs | Outputs | Source |
|---|---|---|---|---|
| `load_charnes1978()` | 6 | 2 | 2 | Charnes, Cooper, Rhodes (1978) — the original CCR example |
| `load_charnes1981()` | 12 schools | 5 | 3 | Charnes, Cooper, Rhodes (1981) — Program Follow-Through study |
| `load_banker1984()` | 10 | 2 | 1 | Banker, Charnes, Cooper (1984) — VRS demonstration |
| `load_sherman_gold_1985()` | 14 bank branches | 5 | 4 | Sherman, Gold (1985) — bank branch efficiency |

These datasets are used by the verification harness to replicate **exact** published efficiency scores (including rationals like 6/7, 12/19, 1/3) — see [Verification](verification/overview.md).

## Realistic synthetic

| Loader | DMUs | Sector | Best for |
|---|---|---|---|
| `load_hospitals()` | 16 | Healthcare | SBM, slacks |
| `load_universities()` | 15 | Higher education | CCR/BCC, weight restrictions |
| `load_airlines()` | 15 | Aviation | DDF, undesirable (CO₂) outputs |
| `load_insurance()` | 15 | Finance | Two-stage |
| `load_electricity()` | 16 | Utilities | NIRS / NDRS comparison |
| `load_farms()` | 16 | Agriculture | Russell, ERM |
| `load_banks()` | 12 | Finance | Two-stage relational |

## Real and panel

| Loader | Shape | Notes |
|---|---|---|
| `load_countries_eu()` | 27 EU members | 2024 snapshot — GDP, employment, R&D, CO₂ |
| `load_panel_hospitals()` | 12 × 4 years | For Malmquist, window, dynamic SBM |

## Live API loaders

For up-to-date data, `pydeax` also wraps the following public statistical APIs:

- **OECD** (`pydeax.sources.oecd`)
- **Eurostat** (`pydeax.sources.eurostat`) — with smart filter prompt for HTTP-413 large queries
- **World Bank** (`pydeax.sources.worldbank`)
- **IMF**, **WHO**, **ILO**, **FAO**, **ECB**, **SURS** (Slovenian statistics)
- **Our World in Data** (`pydeax.sources.owid`)

Each loader returns a tidy DataFrame and accepts role hints so you can chain straight into a model. See `examples/06_eurostat_pipeline.py` for an end-to-end pipeline.
