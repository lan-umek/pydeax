# GUI tour

The PySide6 desktop application packages the entire DEA workflow into eight tabs. Launch with:

```bash
pydeax-app
```

The window opens with the **Light blue** accent palette by default; you can change it from **View → Appearance**.

!!! tip "Screenshots coming"
    This page will be updated with annotated screenshots once v0.1.0 is tagged. The text below describes each tab so you know what to expect.

## Tab 1 — Data

Load any built-in dataset (File → Open built-in), import a CSV / XLSX / Stata / SPSS / SAS file (File → Open…), or pull live data from the public API loaders (File → Fetch external data…). The selected DataFrame is shown with sortable columns and inline filtering.

## Tab 2 — Roles

Drag-and-drop columns between the **Inputs**, **Outputs**, **DMU**, and **Time** boxes. Numeric columns are detected automatically; text columns become candidate DMU identifiers. Roles propagate to every downstream tab.

The +/- buttons in each role's header let you bulk-add or remove all columns of a given numeric type.

## Tab 3 — Preprocess

Optional. Apply transformations (normalize, log, range-shift for negative values, missing imputation) before running a model. The committed preprocessing is recorded so the report cites the exact pipeline.

## Tab 4 — Models

Pick from the 49+ registered models. Models that don't fit the current variable roles are greyed out with a 🚫 icon and a *[needs Time]* / *[needs ≥2 inputs]* hint, so you immediately see what's available. The orientation dropdown (input / output / non-oriented) and an *Advanced…* dialog cover special cases (super-efficiency, weight restrictions, panel decomposition, fuzzy α-cuts, …).

Click **Run** — the result appears in the table on the right and is shared with all other tabs.

## Tab 5 — Plots

Built-in matplotlib (and optional Plotly) charts: efficiency distribution with mean line, peer-influence heatmap, frontier projection (2D), slack bars, scenario sensitivity. Toggle gridlines, legend, mean line, and axis colors from the side panel; export PNG/SVG with one click.

## Tab 6 — Statistics

Correlation matrix (Pearson / Spearman / Kendall), pairwise scatter, group comparison tests (t-test, Mann–Whitney, ANOVA, Kruskal–Wallis), regressions (OLS / Tobit / Logit), jackknife sensitivity. Scrollable sub-tabs for each group; results are exportable to XLSX.

## Tab 7 — AI outputs

Every result from **File → AI…** (suggest model, describe dataset, explain DMU, generate YAML, …) is logged here with timestamp and source prompt. Tick the entries you want carried into the auto-generated report. You can edit the AI text in place — your edits are what appear in the report.

## Tab 8 — Report

Tick which sections to include (Summary, Methodology, Top performers, Bottom performers, Peers, AI outputs, References, Custom extras), set top/bottom N, choose a format (Word, PDF, HTML, PowerPoint, Markdown, LaTeX, Excel) and click **Generate report**. All formats are produced from the same source so the content is identical across them. A *Quick Markdown preview* button renders the report into the preview pane without writing a file.

---

## Menu bar

- **File** — open / save / fetch external data, AI submenu, Recent files, Save / Open project (`.pydeax-project`)
- **View → Dark mode** (Ctrl+Shift+D)
- **View → Appearance** — accent colour (7 presets + Custom…), font family (12 presets + system picker), font size (8–16 pt), Reset to defaults
- **Advanced** — Save / run YAML experiment, Advanced models dialog
- **Help** — About

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| Ctrl+O | Open file |
| Ctrl+S | Save project |
| Ctrl+R | Run model |
| Ctrl+Shift+D | Toggle dark mode |
| Ctrl+, | AI settings |
| F5 | Re-run with current settings |
