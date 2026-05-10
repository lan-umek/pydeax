# pydeax

**pydeax** je celovit Python paket za **Data Envelopment Analysis (DEA)** z vgrajenimi vizualizacijami, javnimi dataseti, API integracijami za OECD / Eurostat / World Bank, in moderno PySide6 namizno aplikacijo za uporabnike brez programerskih izkušenj.

> Status: Alpha (v0.1.0). API se lahko še spreminja.

## Namestitev

```bash
# v projektni mapi (editable install za razvoj)
pip install -e .

# z GUI in API podporo
pip install -e ".[all,dev]"
```

## Struktura paketa

```
src/pydeax/
├── _lp.py              # LP solver abstrakcija (PuLP/CBC, scipy/HiGHS)
├── _result.py          # DEAResult dataclass
├── models/             # vse DEA metode
│   ├── radial.py       # CCR/CRS, BCC/VRS, NIRS, NDRS
│   ├── fdh.py          # Free Disposal Hull
│   ├── additive.py     # Additive model
│   ├── sbm.py          # Slack-Based Measure
│   ├── ddf.py          # Directional Distance Function
│   ├── russell.py      # Russell, ERM/EBM
│   ├── super_efficiency.py
│   ├── cross_efficiency.py
│   ├── undesirable.py
│   ├── weight_restrictions.py
│   ├── malmquist.py
│   ├── window.py
│   ├── dynamic.py
│   ├── two_stage.py
│   ├── three_stage.py  # Fried et al. + SFA prilagoditev
│   ├── network.py      # Network SBM (Tone-Tsutsui)
│   ├── fuzzy.py        # alpha-cut (Kao-Liu) + credibility
│   ├── stochastic.py   # chance-constrained
│   └── bootstrap.py    # Simar-Wilson
├── viz/                # matplotlib vizualizacije
├── datasets/           # vgrajeni javni datasete
├── sources/            # OECD, Eurostat, World Bank
├── app/                # PySide6 namizna aplikacija
└── post.py             # post-DEA: regresija, RTS, projekcije
```

## Hitri primer

```python
import numpy as np
from pydeax import ccr, bcc
from pydeax.datasets import load_charnes1981

data = load_charnes1981()
inputs = data[["x1", "x2", "x3", "x4", "x5"]].values
outputs = data[["y1", "y2", "y3"]].values

res = ccr(inputs, outputs, orientation="input")
print(res.efficiency)
print(res.peers(dmu=0))
```

## Aplikacija

```bash
pydeax-app
```

GUI omogoča:

- nalaganje CSV/Excel ali izbiro vgrajenega dataseta,
- prenos podatkov iz Eurostat / OECD / World Bank,
- označitev spremenljivk kot **input / output / intermediate / non-discretionary / undesirable**,
- izbiro modela in orientacije,
- prikaz tabel, frontier diagramov, slack chartov,
- izvoz rezultatov v Excel ali CSV.

## Pregled implementiranih metod

Glej [`docs/methods.md`](docs/methods.md). Pokrite so radialni in neradialni modeli, vse pomembne razširitve (super-eff, cross-eff, weight restrictions, undesirable outputs), časovne analize (Malmquist, window, dynamic), večstopenjski / network DEA, fuzzy in stohastični DEA, ter Simar–Wilson bootstrap.

## Testiranje lokalno

V mapi `tests/` so pytest enotni testi. V mapi `examples/` so samostojne skripte, ki jih lahko poženeš z `python examples/01_basic_crs_vrs.py` itd.

```bash
pytest -v
python examples/01_basic_crs_vrs.py
```

## Licenca

MIT — glej [LICENSE](LICENSE).
