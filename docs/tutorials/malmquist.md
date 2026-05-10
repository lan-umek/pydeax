# Malmquist productivity

The Malmquist Productivity Index (MPI) decomposes total-factor productivity change between two periods into:

$$
\text{MPI} = \underbrace{\frac{D^{t+1}(x^{t+1}, y^{t+1})}{D^t(x^t, y^t)}}_{\text{efficiency change}} \times \underbrace{\left[ \frac{D^t(x^{t+1}, y^{t+1})}{D^{t+1}(x^{t+1}, y^{t+1})} \cdot \frac{D^t(x^t, y^t)}{D^{t+1}(x^t, y^t)} \right]^{1/2}}_{\text{technical change (frontier shift)}}
$$

`pydeax` computes this from a panel DataFrame in one call.

## Setup

```python
from pydeax.datasets import load_panel_hospitals
from pydeax.models import malmquist

df = load_panel_hospitals()  # 12 hospitals × 4 years
print(df.head())
```

The DataFrame must have columns for **DMU id**, **Time**, the **inputs**, and the **outputs**.

## Run Malmquist

```python
res = malmquist(
    df,
    dmu_col="hospital_id",
    time_col="year",
    inputs=["staff", "beds", "budget"],
    outputs=["admissions", "surgeries"],
    orientation="input",
)
print(res.summary())
```

The result has one row per (DMU, period transition) with:

- `mpi` — total productivity change ($> 1$ = improvement)
- `eff_change` — efficiency change ($> 1$ = catching up to frontier)
- `tech_change` — technical change ($> 1$ = frontier moving outward)
- `pure_eff_change`, `scale_change` — further decomposition under VRS

## Visualise

```python
from pydeax.viz import plot_malmquist_components
plot_malmquist_components(res, dmu="Hospital_03").show()
```

This produces a stacked bar chart showing how much of the productivity change is from catching up vs. frontier shift.

## Alternative indices

Malmquist is the most-cited but not the only choice:

| Index | Function | Property |
|---|---|---|
| Malmquist | `malmquist` | Standard, geometric mean of two reference periods |
| Hicks–Moorsteen | `hicks_moorsteen` | Multiplicatively complete |
| Färe–Primont | `fare_primont` | Transitive (allows multilateral comparisons) |

For more than two periods or asymmetric comparisons, prefer Färe–Primont.

## Caveat

Malmquist requires a balanced panel. If some DMUs are missing in some years, the index for those transitions will be `NaN`. Pre-process with `pydeax.utils.balance_panel(df, ...)` to drop or interpolate.

## Reference

Färe, R., Grosskopf, S., Norris, M., & Zhang, Z. (1994). *Productivity Growth, Technical Progress, and Efficiency Change in Industrialized Countries*. American Economic Review, 84(1), 66–83.
