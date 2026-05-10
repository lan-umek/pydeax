# SBM and slacks

The Slacks-Based Measure (Tone 2001) is a non-radial alternative to CCR/BCC that optimises slacks directly. Use it when:

- You need a measure that is **invariant to units** of inputs and outputs.
- **Slacks** are managerially meaningful (e.g. reducing staff *and* budget by different proportions).
- You want a model that handles **mixed orientations** naturally.

## Run SBM

```python
from pydeax.datasets import load_hospitals
from pydeax.models import sbm

df = load_hospitals()
X = df[["staff", "beds", "budget"]].values
Y = df[["admissions", "surgeries", "outpatient"]].values
names = df["dmu"].tolist()

res = sbm(inputs=X, outputs=Y, names=names, returns="vrs", orientation="non")
print(res.summary())
```

`orientation="non"` is the standard non-oriented SBM. Use `"input"` or `"output"` if you want a one-sided variant.

## Read off slacks

The whole point of SBM is the slack vector. For an inefficient DMU, the slacks tell you exactly how much of each input to reduce and each output to expand:

```python
i = names.index("Hospital_K")
print("Recommended changes for Hospital_K:")
for j, name in enumerate(["staff", "beds", "budget"]):
    s = res.input_slacks(i)[j]
    if s > 1e-6:
        print(f"  {name}: reduce by {s:.1f} ({s / X[i,j] * 100:.1f}%)")
for r, name in enumerate(["admissions", "surgeries", "outpatient"]):
    s = res.output_slacks(i)[r]
    if s > 1e-6:
        print(f"  {name}: increase by {s:.1f} ({s / Y[i,r] * 100:.1f}%)")
```

## Variants

| Variant | When to use | Function |
|---|---|---|
| Standard SBM | Default — non-radial efficiency on positive data | `sbm` |
| Super-efficiency SBM | Rank efficient DMUs against each other | `super_sbm` |
| Range-Directional Measure (RDM) | Negative inputs / outputs allowed | `rdm` |
| Modified SBM (Sharp et al.) | Some negative outputs only | `modified_sbm` |
| Dynamic SBM | Panel data with carry-overs | `dynamic_sbm` |

## Tips

- SBM scores are typically **lower** than CCR scores on the same data — the non-radial measure penalises slacks the radial model ignores.
- Returns to scale: `returns="crs"` or `"vrs"` work the same as in CCR/BCC.
- For very small DMUs (close to zero in some inputs), use `super_sbm` to avoid pathological denominators.

## Reference

Tone, K. (2001). *A slacks-based measure of efficiency in data envelopment analysis*. European Journal of Operational Research, 130(3), 498–509.
