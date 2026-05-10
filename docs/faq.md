# FAQ

## My efficiency score is greater than 1. Is that wrong?

Usually no — it depends on which model and orientation you ran.

- **Input-oriented CCR/BCC**: efficiency is bounded in $(0, 1]$. A score $> 1$ would indicate a bug or numerical issue. Open an issue with a minimal repro.
- **Output-oriented**: scores are in $[1, \infty)$. A score of 1.25 means the DMU could expand outputs by 25% while keeping inputs fixed.
- **Super-efficiency**: efficient DMUs receive scores $\ge 1$ — that's the whole point of the model.
- **Cross-efficiency**: aggregated scores can exceed 1 due to averaging across multiple weight schemes.

## My LP says "infeasible". What now?

Most often this means the convexity / disposability assumptions clash with the data — for example, output-oriented BCC on a DMU whose output is dominated by no convex combination of observed units. Try:

1. Switch orientation (input ↔ output).
2. Switch RTS (CCR ↔ BCC ↔ FDH).
3. Check for negative or zero values in inputs/outputs (use the Preprocess tab to range-shift).
4. Run `pydeax.utils.diagnose(X, Y)` for a structural check.

## How do I handle negative outputs?

Use `rdm` (Range Directional Measure) or `modified_sbm` from `pydeax.models`. Both are designed for problems where some outputs (or inputs) are negative.

## How do I cite pydeax in a paper?

See [Home → Cite](index.md#cite). The `CITATION.cff` at the project root is the canonical source.

## Can I use my own LP solver?

Yes. By default `pydeax` uses PuLP with the bundled CBC solver. You can pass `solver="HiGHS"` (scipy) or `solver="GLPK"` (if `glpk_solver` is installed) to any model. For commercial solvers (Gurobi, CPLEX), see the `pydeax.solvers` module.

## Why does the GUI grey out some models?

The GUI checks variable roles against each model's requirements. Malmquist needs a Time column; two-stage needs intermediate variables marked as such. The greyed-out items show *[needs Time]* / *[needs intermediate]* hints so you know what to add.

## Where are saved projects stored?

`.pydeax-project` files are zip archives containing `manifest.json` and `data.csv`. You choose where to save with **File → Save project**. Recent projects are listed under **File → Recent**.

## Does pydeax send my data anywhere?

No. All DEA computation is local. The optional **AI** menu (suggest model, describe DMU, generate YAML) sends prompts to whichever LLM endpoint you configure under *AI Settings* — by default this is OpenAI; you can point it to a local Ollama / vLLM server for fully air-gapped use. Without an API key, the AI menu is simply hidden / disabled.

## How accurate are the results?

`pydeax` is verified against:

- **Exact published values** (Charnes 1978, Banker 1984, Sherman–Gold 1985) to within machine precision.
- **17 mathematical invariants** (scale invariance, monotonicity, frontier idempotence, …) — 420/420 pass.
- **Cross-solver consistency** with scipy HiGHS and R's *Benchmarking* package — 60/60 pass.

See [Verification](verification/overview.md) for the full report. If you find a discrepancy, open an issue with a minimal example.
