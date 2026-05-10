# Quickstart

Five things you'll learn in the next ten minutes:

1. Run a basic CCR (input-oriented, CRS) DEA on a built-in dataset.
2. Switch to a BCC (VRS) model and compare.
3. Read off slacks and reference sets.
4. Plot the efficient frontier.
5. Generate a Word report with one function call.

---

## 1. Load a dataset

`pydeax` ships with 13 datasets — classic textbook examples plus realistic synthetic data and one EU snapshot. The classic Charnes–Cooper–Rhodes (1978) problem is a good starting point:

```python
from pydeax.datasets import load_charnes1978

df = load_charnes1978()
print(df)
```

```
   dmu   x1   x2   y1   y2
0   P1  4.0  3.0  3.0  4.0
1   P2  5.0  3.0  4.0  3.0
2   P3  6.0  4.0  4.0  4.0
…
```

`x1`, `x2` are inputs and `y1`, `y2` outputs. `dmu` labels the decision-making units.

---

## 2. Run CCR (CRS, input-oriented)

```python
from pydeax.models import ccr

X = df[["x1", "x2"]].values
Y = df[["y1", "y2"]].values
names = df["dmu"].tolist()

res = ccr(inputs=X, outputs=Y, names=names, orientation="input")
print(res.summary())
```

The result object exposes:

- `res.eff` — efficiency scores (length *n*)
- `res.lambdas` — reference-set weights (*n × n*)
- `res.slacks` — input/output slacks
- `res.peers(i)` — list of (peer name, lambda) tuples for DMU *i*
- `res.summary()` — a tidy DataFrame ready to print or export

---

## 3. Switch to BCC (VRS)

Because BCC adds the convexity constraint $\sum_j \lambda_j = 1$, scale-inefficient units that look bad under CCR may be efficient under BCC. The difference between the two scores measures **scale efficiency**.

```python
from pydeax.models import bcc

ccr_res = ccr(inputs=X, outputs=Y, names=names, orientation="input")
bcc_res = bcc(inputs=X, outputs=Y, names=names, orientation="input")

scale_eff = ccr_res.eff / bcc_res.eff
for n, c, b, s in zip(names, ccr_res.eff, bcc_res.eff, scale_eff):
    print(f"{n}: CCR={c:.3f}  BCC={b:.3f}  Scale={s:.3f}")
```

---

## 4. Inspect peers and slacks

For any inefficient DMU, the LP solution tells you (a) which efficient units it should be benchmarked against and (b) by how much each input/output should change to reach the frontier.

```python
i = names.index("P4")  # an inefficient DMU
print("Peers of P4:")
for peer, lam in res.peers(i):
    print(f"  {peer}: λ = {lam:.3f}")

print("\nInput slacks (radial reduction + slack):")
print(res.input_slacks(i))
print("\nOutput slacks:")
print(res.output_slacks(i))
```

---

## 5. Plot the frontier

For 2-input or 2-output problems, you can visualize the frontier directly. Otherwise, `pydeax.viz` offers efficiency distributions, peer-influence heatmaps, slack bars, and more.

```python
from pydeax.viz import plot_frontier_2d
plot_frontier_2d(res, x_idx=0, y_idx=0).show()
```

The same plots are available without code in the [desktop GUI](gui-tour.md) — open any tab under *Plots* after running a model.

---

## 6. Generate a multi-section report

```python
from pydeax.report import generate_report

generate_report(
    res,
    out_path="charnes1978_report.docx",
    fmt="docx",
    title="Charnes 1978 — CCR analysis",
    dataset_name="charnes1978",
    sections=["summary", "methodology", "top", "bottom", "peers", "references"],
    n_top=5, n_bottom=5,
)
```

`fmt` accepts `"docx"`, `"pdf"`, `"pptx"`, `"html"`, `"md"`, `"md_github"`, `"tex"`, `"tex_paper"`, or `"xlsx"` — same source, identical content across all formats.

---

## What's next

- [Browse all 49+ models](models.md) to pick the right tool for your problem.
- Read the [GUI tour](gui-tour.md) for the no-code workflow.
- Try the [CCR & BCC tutorial](tutorials/ccr-bcc.md) for a more thorough walkthrough on a realistic dataset.
- See [Verification](verification/overview.md) for how `pydeax` proves its results match the literature.
