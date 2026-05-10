# Simar–Wilson bootstrap

DEA scores are deterministic: re-running the LP gives the same answer. But the underlying frontier is estimated from a sample, so each score has sampling uncertainty. The Simar–Wilson (1998) bootstrap quantifies this with **bias-corrected efficiency** and **confidence intervals**.

## Setup

```python
from pydeax.datasets import load_hospitals
from pydeax.models import simar_wilson_bootstrap, ccr

df = load_hospitals()
X = df[["staff", "beds", "budget"]].values
Y = df[["admissions", "surgeries"]].values
names = df["dmu"].tolist()
```

## Run the bootstrap

```python
res = simar_wilson_bootstrap(
    inputs=X, outputs=Y, names=names,
    base_model="ccr", orientation="input",
    n_replications=2000,
    bandwidth="silverman",
    seed=42,
)
print(res.summary())
```

Returns a DataFrame with:

- `eff` — original DEA score
- `eff_bc` — bias-corrected score
- `bias` — estimated bias
- `ci_lower`, `ci_upper` — 95% confidence interval (you can change `alpha=`)
- `bias_se` — standard error of bias estimate

## Interpret

The bias-corrected score is generally **lower** than the original — DEA tends to over-estimate efficiency in finite samples because the empirical frontier sits inside the true frontier. The confidence interval tells you how much of the apparent efficiency gap is signal vs noise.

```python
import matplotlib.pyplot as plt

import numpy as np
order = np.argsort(res.summary()["eff_bc"])
plt.errorbar(
    np.arange(len(names)),
    res.summary()["eff_bc"].values[order],
    yerr=[res.summary()["eff_bc"].values[order] - res.summary()["ci_lower"].values[order],
          res.summary()["ci_upper"].values[order] - res.summary()["eff_bc"].values[order]],
    fmt='o',
)
plt.axhline(1, color='gray', linestyle='--')
plt.ylabel("Bias-corrected efficiency (95% CI)")
plt.xticks(np.arange(len(names)), [names[i] for i in order], rotation=45)
plt.tight_layout(); plt.show()
```

## Performance

The bootstrap solves $n \times R$ LPs, where $R$ is the number of replications. For $n = 50$ DMUs and $R = 2000$, expect ~30 seconds with the default CBC solver. Use `solver="HiGHS"` for ~3× speedup, or `n_jobs=-1` to parallelise.

## When to use

- Always, when reporting DEA scores in academic work — referees increasingly expect CIs.
- Especially when the **sample size is modest** ($n < 30$) — bias is most pronounced.
- When you want to **rank DMUs** robustly — overlapping CIs warn against over-interpreting small score differences.

## Reference

Simar, L., & Wilson, P. W. (1998). *Sensitivity analysis of efficiency scores: How to bootstrap in nonparametric frontier models*. Management Science, 44(1), 49–61.
