# CCR & BCC basics

The two foundational radial DEA models. CCR assumes constant returns to scale; BCC adds the convexity constraint to allow variable returns. Their ratio gives **scale efficiency**.

## Setup

```python
import numpy as np
import pandas as pd
from pydeax.datasets import load_universities
from pydeax.models import ccr, bcc

df = load_universities()
print(df.head())
```

`load_universities()` returns 15 institutions with three inputs (academic staff, non-academic staff, operating budget) and two outputs (graduates, publications).

## Run both models

```python
inputs  = ["staff_acad", "staff_admin", "budget_meur"]
outputs = ["graduates", "publications"]
X = df[inputs].values
Y = df[outputs].values
names = df["dmu"].tolist()

ccr_res = ccr(inputs=X, outputs=Y, names=names, orientation="input")
bcc_res = bcc(inputs=X, outputs=Y, names=names, orientation="input")
```

## Compare scores

```python
table = pd.DataFrame({
    "dmu":   names,
    "CCR":   np.round(ccr_res.eff, 3),
    "BCC":   np.round(bcc_res.eff, 3),
    "Scale": np.round(ccr_res.eff / bcc_res.eff, 3),
})
table = table.sort_values("CCR", ascending=False)
print(table.to_string(index=False))
```

Interpretation:

- **CCR = 1, BCC = 1**: globally efficient (technically and at optimal scale).
- **CCR < 1, BCC = 1**: technically efficient but operating at a sub-optimal scale.
- **CCR < 1, BCC < 1**: technically inefficient.

## Identify peers

For each inefficient DMU, look at which efficient units it should benchmark against:

```python
i = names.index("UniK")
print(f"Peers of UniK (CCR):")
for peer, lam in ccr_res.peers(i):
    print(f"  {peer}: λ = {lam:.3f}")
```

Peers with high $\lambda$ are the most influential reference points. Compare their input/output mix to UniK to see what specific change would push UniK toward the frontier.

## Plot the frontier (2D projection)

For a quick visual, project onto two of the inputs/outputs:

```python
from pydeax.viz import plot_frontier_2d
plot_frontier_2d(ccr_res, x_idx=0, y_idx=0).show()
```

For multi-dimensional problems, use `plot_efficiency_distribution(ccr_res, show_mean=True)` and `plot_peer_heatmap(ccr_res)` to inspect structure.

## Switch orientation

Output-oriented CCR maximises outputs while holding inputs constant:

```python
ccr_out = ccr(inputs=X, outputs=Y, names=names, orientation="output")
print(ccr_out.eff)
```

For CRS the input-oriented and output-oriented scores are reciprocals: $\theta_{\text{out}} = 1 / \theta_{\text{in}}$. For VRS this no longer holds, so the choice of orientation matters.

## Sanity checks

The verification harness exercises CCR and BCC against the Charnes 1978 and Banker 1984 datasets, reproducing exact rationals (6/7, 12/19, 5/6, 5/7, 1/3) to within $10^{-9}$. If you suspect a numerical issue, run the same input through `verification/build_baselines.py` to compare against the golden baseline.

## Where to go next

- [SBM and slacks](sbm.md) — for cases where slacks matter beyond the radial contraction.
- [Malmquist productivity](malmquist.md) — for panel data with multiple time periods.
- [Theory primer](../theory.md) — for the LP formulations behind CCR/BCC.
