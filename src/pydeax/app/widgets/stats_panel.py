"""
Statistics tab - all sub-tabs use PlotPanel (color, gridlines, save).

  1. Correlations            - heatmap + correlation-with-efficiency table
  2. Group comparison        - efficient vs inefficient (table + boxplot)
  3. Regression              - OLS / Tobit / Logit + coefficient plot
  4. Distribution            - Shapiro / AD / KS + Q-Q plot
  5. Sensitivity             - variable importance + jackknife
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QLabel, QPushButton,
    QComboBox, QTableView, QHeaderView, QFrame, QFormLayout, QListWidget,
    QListWidgetItem, QAbstractItemView, QGroupBox, QTextEdit, QCheckBox,
    QSizePolicy, QMessageBox, QScrollArea,
)

from .results_table import DataFrameModel
from ._table_export import attach_table_export
from .plot_panel import PlotPanel, PALETTES
from ...stats import (correlation_matrix, correlation_with_efficiency,
                       compare_efficient_vs_inefficient,
                       ols_efficiency, tobit_efficiency, logit_efficiency,
                       distribution_tests, jackknife, variable_importance)
from ...stats.viz import (plot_correlation_heatmap, plot_group_comparison,
                            plot_qq, plot_coef, plot_scatter)


class StatsPanel(QWidget):
    """Panel that runs after a DEA model has produced an efficiency vector."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._result = None
        self._df: Optional[pd.DataFrame] = None
        self._roles: dict = {}
        # cached intermediate results (so the plot callbacks can render after Run)
        self._corr_cache: Optional[dict] = None
        self._group_var: Optional[str] = None
        self._reg_result: Optional[dict] = None
        self._scatter_x: Optional[str] = None
        self._scatter_y: Optional[str] = None
        self._build()

    def set_data(self, result, df: pd.DataFrame, roles: dict, dmu_col: str):
        # Reset all caches and tables/plots
        self._result = result
        self._roles = roles or {}
        self._corr_cache = None
        self._group_var = None
        self._reg_result = None
        self._scatter_x = None
        self._scatter_y = None
        if df is None or len(df) == 0 or result is None:
            self._df = None
            self._df_with_eff = None
            empty = pd.DataFrame()
            self.mdl_corr_eff.setDataFrame(empty)
            self.mdl_group.setDataFrame(empty)
            self.mdl_reg.setDataFrame(empty)
            self.mdl_vi.setDataFrame(empty)
            self.mdl_jk.setDataFrame(empty)
            self.txt_dist.clear()
            self.txt_reg_summary.clear()
            self.lst_reg_predictors.clear()
            self.cb_box_var.clear()
            self.cb_sc_x.clear(); self.cb_sc_y.clear()
            for plot in (self.plot_corr, self.plot_box, self.plot_reg,
                          self.plot_qq, self.plot_scatter):
                try: plot.replot()
                except Exception: pass
            self.lbl_state.setText("Run a model first.")
            return
        if dmu_col and dmu_col in df.columns:
            self._df = df.set_index(dmu_col)
        else:
            self._df = df.copy()
        eff = pd.Series(np.asarray(result.efficiency, float),
                        index=self._df.index, name="efficiency")
        self._df_with_eff = self._df.join(eff, how="left")
        self._refresh_regression_predictors()
        self.lbl_state.setText(
            f"<b>{len(self._df)}</b> DMUs &middot; model = <b>{result.model}</b> &middot; "
            f"mean efficiency = {np.nanmean(result.efficiency):.4f}")

    # ============================================================ UI
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(8)
        self.lbl_state = QLabel("Run a model first.")
        self.lbl_state.setProperty("role", "subtitle")
        outer.addWidget(self.lbl_state)

        sub = QTabWidget()
        for label, builder in [
            ("Correlations",            self._build_corr_tab),
            ("Efficient vs inefficient", self._build_group_tab),
            ("Regression",              self._build_reg_tab),
            ("Distribution",            self._build_dist_tab),
            ("Sensitivity",             self._build_sens_tab),
        ]:
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            sa.setFrameShape(QFrame.NoFrame)
            sa.setWidget(builder())
            sub.addTab(sa, label)
        outer.addWidget(sub, 1)

    # ---------- Correlations
    def _build_corr_tab(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setSpacing(8)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Method:"))
        self.cb_corr_method = QComboBox()
        self.cb_corr_method.addItems(["pearson", "spearman", "kendall"])
        bar.addWidget(self.cb_corr_method)
        btn = QPushButton("Run"); btn.clicked.connect(self._run_corr)
        bar.addWidget(btn); bar.addStretch(1)
        lay.addLayout(bar)

        # ---- top row: table + heatmap
        top = QHBoxLayout()
        left = QFrame(); left.setProperty("card", True)
        ll = QVBoxLayout(left); ll.setContentsMargins(10, 10, 10, 10)
        ll.addWidget(QLabel("Correlation with efficiency"))
        self.tbl_corr_eff = QTableView(); self.tbl_corr_eff.setSortingEnabled(True)
        self.mdl_corr_eff = DataFrameModel(); self.tbl_corr_eff.setModel(self.mdl_corr_eff)
        attach_table_export(self.tbl_corr_eff, lambda m=self.mdl_corr_eff: m.dataFrame(), default_name="corr_eff")
        self.tbl_corr_eff.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        ll.addWidget(self.tbl_corr_eff, 1)
        top.addWidget(left, 2)
        self.plot_corr = PlotPanel(plot_id="correlation_heatmap",
                                    default_title="Correlation matrix",
                                    replot_callback=self._cb_corr)
        self.plot_corr._opts["color"]  = "#0E4D64"
        top.addWidget(self.plot_corr, 3)
        lay.addLayout(top, 3)

        # ---- bottom row: pairwise scatter explorer
        scatter_box = QFrame(); scatter_box.setProperty("card", True)
        sl = QVBoxLayout(scatter_box); sl.setContentsMargins(10, 10, 10, 10); sl.setSpacing(6)
        ttl = QLabel("Pairwise scatter explorer")
        ttl.setProperty("role", "card-title"); sl.addWidget(ttl)
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("X:"))
        self.cb_sc_x = QComboBox()
        self.cb_sc_x.currentTextChanged.connect(self._on_scatter_changed)
        ctrl.addWidget(self.cb_sc_x)
        ctrl.addWidget(QLabel("Y:"))
        self.cb_sc_y = QComboBox()
        self.cb_sc_y.currentTextChanged.connect(self._on_scatter_changed)
        ctrl.addWidget(self.cb_sc_y)
        self.ck_sc_labels = QCheckBox("Show DMU labels"); self.ck_sc_labels.setChecked(False)
        self.ck_sc_labels.toggled.connect(self._on_scatter_changed)
        ctrl.addWidget(self.ck_sc_labels)
        ctrl.addStretch(1)
        sl.addLayout(ctrl)
        self.plot_scatter = PlotPanel(plot_id="scatter",
                                        default_title="",
                                        replot_callback=self._cb_scatter)
        self.plot_scatter._opts["color"]  = "#1A6E8E"
        sl.addWidget(self.plot_scatter, 1)
        lay.addWidget(scatter_box, 3)
        return w

    def _meaningful_columns(self):
        """Return numeric columns excluding the noise (index, Time, DMU IDs)."""
        if self._df_with_eff is None:
            return []
        skip = {"index", "Time", "level_0", "level_1"}
        # Also skip columns assigned to DMU / Time / Non-discretionary roles
        for col, role in (self._roles or {}).items():
            if role in ("DMU", "Time", "Non-discretionary"):
                skip.add(col)
        return [c for c in self._df_with_eff.select_dtypes(include="number").columns
                if c not in skip]

    def _run_corr(self):
        if self._df is None: return
        method = self.cb_corr_method.currentText()
        # Restrict to meaningful columns to avoid junk like 'index', 'Time' in heatmap
        cols = self._meaningful_columns()
        if "efficiency" not in cols and "efficiency" in self._df_with_eff.columns:
            cols = cols + ["efficiency"]
        clean = self._df_with_eff[cols]
        cm = correlation_matrix(clean, method=method)
        # correlation_with_efficiency on the clean df (without efficiency itself)
        sub = clean.drop(columns=[c for c in ["efficiency"] if c in clean.columns])
        cwe = correlation_with_efficiency(self._result.efficiency, sub, method=method)
        self.mdl_corr_eff.setDataFrame(cwe.reset_index().round(4))
        self._corr_cache = {"cm": cm, "method": method}
        self.plot_corr._opts["title"] = f"{method.title()} correlation matrix"
        self.plot_corr.ed_title.setText(self.plot_corr._opts["title"])
        self.plot_corr.replot()
        # Populate scatter combos with the same clean cols
        prev_x = self.cb_sc_x.currentText()
        prev_y = self.cb_sc_y.currentText()
        self.cb_sc_x.blockSignals(True); self.cb_sc_y.blockSignals(True)
        self.cb_sc_x.clear(); self.cb_sc_y.clear()
        self.cb_sc_x.addItems(cols); self.cb_sc_y.addItems(cols)
        # Sensible defaults: first non-eff variable on X, efficiency on Y
        non_eff = [c for c in cols if c != "efficiency"]
        self.cb_sc_x.setCurrentText(prev_x if prev_x in cols else (non_eff[0] if non_eff else cols[0]))
        self.cb_sc_y.setCurrentText(prev_y if prev_y in cols else
                                    ("efficiency" if "efficiency" in cols else cols[-1]))
        self.cb_sc_x.blockSignals(False); self.cb_sc_y.blockSignals(False)
        self._on_scatter_changed()

    def _cb_corr(self, ax, opts):
        if not self._corr_cache:
            ax.text(0.5, 0.5, "Click Run", ha="center", va="center",
                    transform=ax.transAxes); return
        plot_correlation_heatmap(self._corr_cache["cm"]["corr"],
                                  pvalues=self._corr_cache["cm"]["pvalues"],
                                  ax=ax, title="")

    def _on_scatter_changed(self, *args):
        x = self.cb_sc_x.currentText() if hasattr(self, "cb_sc_x") else None
        y = self.cb_sc_y.currentText() if hasattr(self, "cb_sc_y") else None
        if not x or not y:
            return
        self._scatter_x, self._scatter_y = x, y
        self.plot_scatter.replot()

    def _cb_scatter(self, ax, opts):
        if (self._df_with_eff is None or not self._scatter_x
                or not self._scatter_y):
            ax.text(0.5, 0.5, "Click Run above to populate variables",
                    ha="center", va="center", transform=ax.transAxes); return
        df = self._df_with_eff
        if self._scatter_x not in df.columns or self._scatter_y not in df.columns:
            ax.text(0.5, 0.5, "Variable not found", ha="center", va="center",
                    transform=ax.transAxes); return
        labels = df.index.astype(str).tolist() if self.ck_sc_labels.isChecked() else None
        plot_scatter(df[self._scatter_x].values,
                      df[self._scatter_y].values,
                      ax=ax,
                      color=opts["color"],
                      trend=True,
                      point_labels=labels,
                      xlabel=self._scatter_x,
                      ylabel=self._scatter_y,
                      title=f"{self._scatter_x}  vs  {self._scatter_y}")

    # ---------- Group comparison
    def _build_group_tab(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setSpacing(8)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Variable for boxplot:"))
        self.cb_box_var = QComboBox()
        self.cb_box_var.currentTextChanged.connect(self._on_box_var_changed)
        bar.addWidget(self.cb_box_var)
        btn = QPushButton("Run"); btn.clicked.connect(self._run_group)
        bar.addWidget(btn); bar.addStretch(1)
        lay.addLayout(bar)

        body = QHBoxLayout()
        left = QFrame(); left.setProperty("card", True)
        ll = QVBoxLayout(left); ll.setContentsMargins(10, 10, 10, 10)
        ll.addWidget(QLabel("Per-variable mean comparison"))
        self.tbl_group = QTableView(); self.tbl_group.setSortingEnabled(True)
        self.mdl_group = DataFrameModel(); self.tbl_group.setModel(self.mdl_group)
        attach_table_export(self.tbl_group, lambda m=self.mdl_group: m.dataFrame(), default_name="group")
        self.tbl_group.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        ll.addWidget(self.tbl_group, 1)
        body.addWidget(left, 3)

        self.plot_box = PlotPanel(plot_id="group_boxplot",
                                   default_title="Efficient vs inefficient",
                                   replot_callback=self._cb_group)
        self.plot_box._opts["color"]  = "#1A6E8E"
        self.plot_box._opts["color2"] = "#E0A458"
        self.plot_box._set_swatch(self.plot_box.lbl_color,  "#1A6E8E")
        self.plot_box._set_swatch(self.plot_box.lbl_color2, "#E0A458")
        body.addWidget(self.plot_box, 2)
        lay.addLayout(body, 1)
        return w

    def _run_group(self):
        if self._df is None or self._result is None: return
        try:
            tbl = compare_efficient_vs_inefficient(self._result.efficiency, self._df)
        except Exception as e:
            QMessageBox.warning(self, "Group comparison", str(e)); return
        self.mdl_group.setDataFrame(tbl.reset_index().round(4))
        if self.cb_box_var.count() == 0:
            self.cb_box_var.addItems(list(self._df.select_dtypes(include="number").columns))
        self._group_var = self.cb_box_var.currentText()
        self.plot_box.replot()

    def _on_box_var_changed(self, var: str):
        if not var: return
        self._group_var = var
        self.plot_box.replot()

    def _cb_group(self, ax, opts):
        if self._df is None or self._result is None or not self._group_var:
            ax.text(0.5, 0.5, "Click Run", ha="center", va="center",
                    transform=ax.transAxes); return
        is_eff = (np.abs(np.asarray(self._result.efficiency, float) - 1.0) < 1e-6).astype(int)
        plot_group_comparison(self._df[self._group_var].to_numpy(), is_eff, ax=ax,
                                show_mean=opts.get("show_mean", True),
                                title=f"{self._group_var}: efficient (1) vs inefficient (0)")

    # ---------- Regression
    def _build_reg_tab(self):
        w = QWidget(); lay = QHBoxLayout(w); lay.setSpacing(8)
        cfg = QFrame(); cfg.setProperty("card", True); cfg.setMinimumWidth(320)
        cf = QVBoxLayout(cfg); cf.setContentsMargins(12, 12, 12, 12); cf.setSpacing(8)
        cf.addWidget(QLabel("<b>Regression of efficiency on contextual variables</b>"))
        intro = QLabel("Pick a model and predictors, then click Run. Results: "
                        "coefficient table on the right, plus coef plot.")
        intro.setProperty("role", "hint"); intro.setWordWrap(True)
        cf.addWidget(intro)
        cf.addWidget(QLabel("Model:"))
        self.cb_reg_model = QComboBox()
        self.cb_reg_model.addItems(["OLS", "Tobit (0..1)", "Logit"])
        cf.addWidget(self.cb_reg_model)
        cf.addWidget(QLabel("Predictors (Ctrl/Shift to multi-select):"))
        self.lst_reg_predictors = QListWidget()
        self.lst_reg_predictors.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.lst_reg_predictors.setMinimumHeight(160)
        cf.addWidget(self.lst_reg_predictors)
        self.ck_reg_const = QCheckBox("Include constant")
        self.ck_reg_const.setChecked(True)
        cf.addWidget(self.ck_reg_const)
        btn = QPushButton("Run regression"); btn.clicked.connect(self._run_reg)
        cf.addWidget(btn)
        cf.addWidget(QLabel("Fit metrics:"))
        self.txt_reg_summary = QTextEdit(); self.txt_reg_summary.setReadOnly(True)
        self.txt_reg_summary.setMinimumHeight(140)
        cf.addWidget(self.txt_reg_summary, 1)
        lay.addWidget(cfg, 0)

        right = QFrame(); right.setProperty("card", True)
        rl = QVBoxLayout(right); rl.setContentsMargins(8, 8, 8, 8); rl.setSpacing(6)
        rl.addWidget(QLabel("<b>Coefficients</b>"))
        self.tbl_reg = QTableView(); self.tbl_reg.setSortingEnabled(True)
        self.mdl_reg = DataFrameModel(); self.tbl_reg.setModel(self.mdl_reg)
        attach_table_export(self.tbl_reg, lambda m=self.mdl_reg: m.dataFrame(), default_name="reg")
        self.tbl_reg.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_reg.setMaximumHeight(180)
        rl.addWidget(self.tbl_reg, 0)
        self.plot_reg = PlotPanel(plot_id="regression_coef",
                                    default_title="Coefficients (95% CI)",
                                    replot_callback=self._cb_reg)
        self.plot_reg._opts["color"]  = "#2E933C"
        self.plot_reg._opts["color2"] = "#C44536"
        self.plot_reg._set_swatch(self.plot_reg.lbl_color,  "#2E933C")
        self.plot_reg._set_swatch(self.plot_reg.lbl_color2, "#C44536")
        rl.addWidget(self.plot_reg, 1)
        lay.addWidget(right, 1)
        return w

    def _refresh_regression_predictors(self):
        if self._df is None: return
        self.lst_reg_predictors.clear()
        for c in self._df.select_dtypes(include="number").columns:
            it = QListWidgetItem(c)
            self.lst_reg_predictors.addItem(it)
        for i in range(self.lst_reg_predictors.count()):
            it = self.lst_reg_predictors.item(i)
            if self._roles.get(it.text()) in ("Inputs", "Non-discretionary"):
                it.setSelected(True)
        self.cb_box_var.clear()
        self.cb_box_var.addItems(list(self._df.select_dtypes(include="number").columns))

    def _run_reg(self):
        if self._result is None or self._df is None: return
        preds = [it.text() for it in self.lst_reg_predictors.selectedItems()]
        if not preds:
            QMessageBox.warning(self, "Regression",
                                "Select at least one predictor."); return
        Xp = self._df[preds]
        kind = self.cb_reg_model.currentText()
        try:
            if kind == "OLS":
                out = ols_efficiency(self._result.efficiency, Xp,
                                      add_constant=self.ck_reg_const.isChecked())
            elif kind.startswith("Tobit"):
                out = tobit_efficiency(self._result.efficiency, Xp,
                                        add_constant=self.ck_reg_const.isChecked())
            elif kind == "Logit":
                out = logit_efficiency(self._result.efficiency, Xp,
                                        add_constant=self.ck_reg_const.isChecked())
            else:
                return
        except Exception as e:
            QMessageBox.critical(self, "Regression failed", str(e)); return

        self._reg_result = out
        self.mdl_reg.setDataFrame(out["summary_df"].reset_index().round(4))
        self.plot_reg.replot()

        lines = [f"<b>Model:</b> {out['model']}",
                 f"<b>n:</b> {out.get('n', '?')}",
                 f"<b>k (vars):</b> {out.get('k', '?')}"]
        if "r_squared" in out:
            lines.append(f"<b>R&sup2;:</b> {out['r_squared']:.4f}")
            lines.append(f"<b>Adj R&sup2;:</b> {out['adj_r_squared']:.4f}")
            lines.append(f"<b>F:</b> {out['f_stat']:.3f} (p = {out['f_pvalue']:.4g})")
        if "log_likelihood" in out:
            lines.append(f"<b>log-lik:</b> {out['log_likelihood']:.3f}")
        if "pseudo_r2" in out:
            lines.append(f"<b>pseudo R&sup2;:</b> {out['pseudo_r2']:.4f}")
        if "sigma" in out:
            lines.append(f"<b>&sigma;:</b> {out['sigma']:.4f}")
        self.txt_reg_summary.setHtml("<br>".join(lines))

    def _cb_reg(self, ax, opts):
        if self._reg_result is None:
            ax.text(0.5, 0.5, "Click Run regression", ha="center", va="center",
                    transform=ax.transAxes); return
        plot_coef(self._reg_result, ax=ax, title="")

    # ---------- Distribution
    def _build_dist_tab(self):
        w = QWidget(); lay = QHBoxLayout(w); lay.setSpacing(8)
        left = QFrame(); left.setProperty("card", True)
        ll = QVBoxLayout(left); ll.setContentsMargins(12, 12, 12, 12)
        ll.addWidget(QLabel("<b>Distribution diagnostics</b>"))
        self.txt_dist = QTextEdit(); self.txt_dist.setReadOnly(True)
        ll.addWidget(self.txt_dist, 1)
        btn = QPushButton("Run"); btn.clicked.connect(self._run_dist)
        ll.addWidget(btn)
        lay.addWidget(left, 1)

        self.plot_qq = PlotPanel(plot_id="qq_plot",
                                  default_title="Normal Q-Q plot",
                                  replot_callback=self._cb_qq)
        self.plot_qq._opts["color"] = "#7B5EA7"
        lay.addWidget(self.plot_qq, 1)
        return w

    def _run_dist(self):
        if self._result is None: return
        d = distribution_tests(self._result.efficiency)
        rows = []
        for k, v in d.items():
            if isinstance(v, dict): continue
            if isinstance(v, float):
                rows.append(f"<b>{k}:</b> {v:.5g}")
            else:
                rows.append(f"<b>{k}:</b> {v}")
        self.txt_dist.setHtml("<br>".join(rows))
        self.plot_qq.replot()

    def _cb_qq(self, ax, opts):
        if self._result is None:
            ax.text(0.5, 0.5, "Click Run", ha="center", va="center",
                    transform=ax.transAxes); return
        plot_qq(self._result.efficiency, ax=ax, title="")

    # ---------- Sensitivity (no charts in this version - tables only)
    def _build_sens_tab(self):
        w = QWidget(); lay = QHBoxLayout(w); lay.setSpacing(8)
        left = QFrame(); left.setProperty("card", True)
        ll = QVBoxLayout(left); ll.setContentsMargins(10, 10, 10, 10)
        ll.addWidget(QLabel("<b>Variable importance (drop one input/output)</b>"))
        self.tbl_vi = QTableView(); self.tbl_vi.setSortingEnabled(True)
        self.mdl_vi = DataFrameModel(); self.tbl_vi.setModel(self.mdl_vi)
        attach_table_export(self.tbl_vi, lambda m=self.mdl_vi: m.dataFrame(), default_name="vi")
        self.tbl_vi.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        ll.addWidget(self.tbl_vi, 1)
        btn1 = QPushButton("Run variable importance")
        btn1.clicked.connect(self._run_vi); ll.addWidget(btn1)
        lay.addWidget(left, 1)

        right = QFrame(); right.setProperty("card", True)
        rl = QVBoxLayout(right); rl.setContentsMargins(10, 10, 10, 10)
        rl.addWidget(QLabel("<b>Jackknife (leave-one-DMU-out)</b>"))
        self.tbl_jk = QTableView(); self.tbl_jk.setSortingEnabled(True)
        self.mdl_jk = DataFrameModel(); self.tbl_jk.setModel(self.mdl_jk)
        attach_table_export(self.tbl_jk, lambda m=self.mdl_jk: m.dataFrame(), default_name="jk")
        self.tbl_jk.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        rl.addWidget(self.tbl_jk, 1)
        btn2 = QPushButton("Run jackknife")
        btn2.clicked.connect(self._run_jk); rl.addWidget(btn2)
        lay.addWidget(right, 1)
        return w

    def _run_vi(self):
        if self._df is None or self._result is None: return
        ins  = [c for c, r in self._roles.items() if r == "Inputs"]
        outs = [c for c, r in self._roles.items() if r == "Outputs"]
        if not ins or not outs:
            QMessageBox.warning(self, "Variable importance",
                                "Mark at least one Input and one Output."); return
        X = self._df[ins].to_numpy(float); Y = self._df[outs].to_numpy(float)
        try:
            vi = variable_importance(X, Y, input_names=ins, output_names=outs,
                                      dmu_names=self._df.index.astype(str).tolist())
        except Exception as e:
            QMessageBox.critical(self, "Variable importance", str(e)); return
        self.mdl_vi.setDataFrame(vi.reset_index().round(4))

    def _run_jk(self):
        if self._df is None or self._result is None: return
        ins  = [c for c, r in self._roles.items() if r == "Inputs"]
        outs = [c for c, r in self._roles.items() if r == "Outputs"]
        if not ins or not outs:
            QMessageBox.warning(self, "Jackknife",
                                "Mark at least one Input and one Output."); return
        X = self._df[ins].to_numpy(float); Y = self._df[outs].to_numpy(float)
        try:
            jk = jackknife(X, Y, dmu_names=self._df.index.astype(str).tolist())
        except Exception as e:
            QMessageBox.critical(self, "Jackknife", str(e)); return
        self.mdl_jk.setDataFrame(
            jk.reset_index().rename(columns={"index": "removed_DMU"})
        )
