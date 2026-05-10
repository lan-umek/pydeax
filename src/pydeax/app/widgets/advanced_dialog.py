"""Advanced DEA models dialog - one home for the A-series tools whose
signatures don't fit the simple 'pick model + click run' pipeline.

Sub-tabs:
* Inverse DEA           - capacity planning per DMU
* Centralized RA        - aggregate-input/output reallocation across all DMUs
* Goal Programming      - target-driven planning
* Imprecise DEA         - interval (uncertainty) bounds on every DMU
* Conditional efficiency- order-m / order-alpha against a Z environment
* DEA hypothesis tests  - Banker / Simar-Wilson RTS, Banker / KS / MW group
"""
from __future__ import annotations
from typing import Optional, List
import numpy as np
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QComboBox, QLineEdit,
    QSpinBox, QDoubleSpinBox, QPushButton, QLabel, QTableView, QHeaderView,
    QFrame, QMessageBox, QGroupBox, QTabWidget, QListWidget, QListWidgetItem,
    QWidget, QTextBrowser, QDialogButtonBox, QCheckBox,
)

from .results_table import DataFrameModel


class AdvancedModelsDialog(QDialog):
    """One-stop shop for A-series advanced models."""

    def __init__(self, df: pd.DataFrame, dmu_col: str,
                  input_cols: List[str], output_cols: List[str],
                  parent=None):
        super().__init__(parent)
        self.setWindowTitle("Advanced DEA models")
        self.resize(900, 720)
        self._df = df
        self._dmu_col = dmu_col
        self._inp = input_cols
        self._out = output_cols
        self._dmus = df[dmu_col].astype(str).tolist() if dmu_col in df.columns else \
                       [f"DMU{i+1}" for i in range(len(df))]
        self._build()

    # ---------- shortcuts
    def _X(self): return self._df[self._inp].to_numpy(float)
    def _Y(self): return self._df[self._out].to_numpy(float)

    # =========================================================== UI build
    def _build(self):
        outer = QVBoxLayout(self); outer.setSpacing(8)
        outer.addWidget(QLabel(
            f"<b>Advanced DEA models</b> &mdash; "
            f"data: {len(self._df)} DMUs &middot; "
            f"{len(self._inp)} inputs &middot; {len(self._out)} outputs"))

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_inverse_tab(),     "Inverse DEA")
        self.tabs.addTab(self._build_centralized_tab(), "Centralized RA")
        self.tabs.addTab(self._build_gp_tab(),          "Goal programming")
        self.tabs.addTab(self._build_imprecise_tab(),   "Imprecise DEA")
        self.tabs.addTab(self._build_conditional_tab(), "Conditional eff")
        self.tabs.addTab(self._build_tests_tab(),       "Hypothesis tests")
        outer.addWidget(self.tabs, 1)

        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)

    # --------------------------------------------------- inverse DEA
    def _build_inverse_tab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(10,10,10,10)
        lay.addWidget(QLabel(
            "<b>Inverse DEA</b> (Wei-Zhang-Zhang 2000) &mdash; given a desired output "
            "change, find the minimum input change that preserves efficiency. "
            "Use it to answer: <i>'how many more doctors does H05 need to handle "
            "+50 outpatients?'</i>"))
        form = QFormLayout()

        self.iv_dmu = QComboBox(); self.iv_dmu.addItems(self._dmus)
        form.addRow("DMU to plan around:", self.iv_dmu)

        self.iv_direction = QComboBox()
        self.iv_direction.addItems(["Input change for given Δ outputs",
                                      "Output change for given Δ inputs"])
        self.iv_direction.currentIndexChanged.connect(self._iv_dir_changed)
        form.addRow("Direction:", self.iv_direction)

        # delta-outputs entry (one spinbox per output dim)
        self.iv_delta_y_widget = QWidget()
        dy_lay = QFormLayout(self.iv_delta_y_widget)
        self.iv_dy = []
        for c in self._out:
            sp = QDoubleSpinBox(); sp.setRange(-1e9, 1e9); sp.setDecimals(2); sp.setValue(0.0)
            dy_lay.addRow(f"  Δ {c}:", sp)
            self.iv_dy.append(sp)
        form.addRow("Δ outputs:", self.iv_delta_y_widget)

        self.iv_delta_x_widget = QWidget()
        dx_lay = QFormLayout(self.iv_delta_x_widget)
        self.iv_dx = []
        for c in self._inp:
            sp = QDoubleSpinBox(); sp.setRange(-1e9, 1e9); sp.setDecimals(2); sp.setValue(0.0)
            dx_lay.addRow(f"  Δ {c}:", sp)
            self.iv_dx.append(sp)
        self.iv_delta_x_widget.hide()
        form.addRow("Δ inputs:", self.iv_delta_x_widget)

        self.iv_rts = QComboBox(); self.iv_rts.addItems(["vrs", "crs", "nirs", "ndrs"])
        form.addRow("RTS:", self.iv_rts)
        lay.addLayout(form)

        btn = QPushButton("Compute"); btn.clicked.connect(self._run_inverse)
        lay.addWidget(btn)

        self.iv_out = QTextBrowser(); self.iv_out.setMinimumHeight(220)
        lay.addWidget(self.iv_out, 1)
        return w

    def _iv_dir_changed(self, idx):
        self.iv_delta_y_widget.setVisible(idx == 0)
        self.iv_delta_x_widget.setVisible(idx == 1)

    def _run_inverse(self):
        from ...models.inverse import (inverse_input_change,
                                          inverse_output_change)
        o = self.iv_dmu.currentIndex()
        rts = self.iv_rts.currentText()
        try:
            if self.iv_direction.currentIndex() == 0:
                dy = [s.value() for s in self.iv_dy]
                res = inverse_input_change(self._X(), self._Y(), o, dy, rts=rts)
                if not res["feasible"]:
                    self.iv_out.setHtml(f"<b>Infeasible:</b> {res['status']}")
                    return
                html = (f"<b>Required input change for {self._dmus[o]}:</b><br>"
                        f"target_efficiency = {res['target_efficiency']:.4f}<br><br>"
                        f"<table border=1 cellpadding=4>"
                        f"<tr><th>Input</th><th>Δ</th><th>New value</th></tr>")
                for i, c in enumerate(self._inp):
                    html += (f"<tr><td>{c}</td>"
                              f"<td>+{res['delta_inputs'][i]:.3f}</td>"
                              f"<td>{res['new_inputs'][i]:.3f}</td></tr>")
                html += "</table>"
                self.iv_out.setHtml(html)
            else:
                dx = [s.value() for s in self.iv_dx]
                res = inverse_output_change(self._X(), self._Y(), o, dx, rts=rts)
                if not res["feasible"]:
                    self.iv_out.setHtml(f"<b>Infeasible:</b> {res['status']}")
                    return
                html = (f"<b>Achievable output change for {self._dmus[o]}:</b><br>"
                        f"target_efficiency = {res['target_efficiency']:.4f}<br><br>"
                        f"<table border=1 cellpadding=4>"
                        f"<tr><th>Output</th><th>Δ</th><th>New value</th></tr>")
                for r, c in enumerate(self._out):
                    html += (f"<tr><td>{c}</td>"
                              f"<td>+{res['delta_outputs'][r]:.3f}</td>"
                              f"<td>{res['new_outputs'][r]:.3f}</td></tr>")
                html += "</table>"
                self.iv_out.setHtml(html)
        except Exception as e:
            QMessageBox.critical(self, "Inverse DEA failed", str(e))

    # --------------------------------------------------- centralized RA
    def _build_centralized_tab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(10,10,10,10)
        lay.addWidget(QLabel(
            "<b>Centralized resource allocation</b> (Lozano-Villa 2004) &mdash; treat the "
            "DMUs as one organisation and reallocate inputs/outputs to maximise "
            "aggregate productivity."))
        form = QFormLayout()
        self.cra_orient = QComboBox()
        self.cra_orient.addItems(["input  (minimise total inputs)",
                                    "output (maximise total outputs)"])
        form.addRow("Orientation:", self.cra_orient)
        self.cra_rts = QComboBox(); self.cra_rts.addItems(["vrs", "crs", "nirs", "ndrs"])
        form.addRow("RTS:", self.cra_rts)
        lay.addLayout(form)
        btn = QPushButton("Compute"); btn.clicked.connect(self._run_centralized)
        lay.addWidget(btn)
        self.cra_table = QTableView()
        self.cra_mdl = DataFrameModel(); self.cra_table.setModel(self.cra_mdl)
        self.cra_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(self.cra_table, 1)
        self.cra_summary = QLabel(""); self.cra_summary.setProperty("role", "subtitle")
        lay.addWidget(self.cra_summary)
        return w

    def _run_centralized(self):
        from ...models.centralized import centralized_input, centralized_output
        rts = self.cra_rts.currentText()
        try:
            if self.cra_orient.currentIndex() == 0:
                res = centralized_input(self._X(), self._Y(), rts=rts,
                                          dmu_names=self._dmus)
                self.cra_summary.setText(
                    f"theta_C = {res['theta_central']:.4f}  "
                    f"({res['input_savings_pct']:.2f}% aggregate input savings)")
            else:
                res = centralized_output(self._X(), self._Y(), rts=rts,
                                           dmu_names=self._dmus)
                self.cra_summary.setText(
                    f"phi_C = {res['phi_central']:.4f}  "
                    f"({res['output_growth_pct']:.2f}% aggregate output growth)")
            # Build per-DMU change DataFrame
            df = pd.DataFrame(index=self._dmus)
            for i, c in enumerate(self._inp):
                df[f"x_{c}_change"] = res["input_change"][:, i]
            for r, c in enumerate(self._out):
                df[f"y_{c}_change"] = res["output_change"][:, r]
            self.cra_mdl.setDataFrame(df.round(2))
        except Exception as e:
            QMessageBox.critical(self, "Centralized RA failed", str(e))

    # --------------------------------------------------- goal programming
    def _build_gp_tab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(10,10,10,10)
        lay.addWidget(QLabel(
            "<b>Goal Programming DEA</b> (Athanassopoulos 1995) &mdash; specify aspiration "
            "targets for each output (and optionally inputs); find the closest "
            "feasible production point in the L1 weighted sense."))
        form = QFormLayout()
        # Target outputs widget
        self.gp_t_out = []
        for c in self._out:
            sp = QDoubleSpinBox(); sp.setRange(-1e12, 1e12); sp.setDecimals(2)
            sp.setValue(float(self._df[c].mean()))
            form.addRow(f"target {c}:", sp)
            self.gp_t_out.append(sp)
        # Target inputs widget (optional, default to mean)
        self.gp_t_in = []
        for c in self._inp:
            sp = QDoubleSpinBox(); sp.setRange(-1e12, 1e12); sp.setDecimals(2)
            sp.setValue(float(self._df[c].mean()))
            form.addRow(f"target {c}:", sp)
            self.gp_t_in.append(sp)
        self.gp_input_pen = QComboBox(); self.gp_input_pen.addItems(
            ["over", "under", "both", "none"])
        form.addRow("Input penalty:", self.gp_input_pen)
        self.gp_output_pen = QComboBox(); self.gp_output_pen.addItems(
            ["under", "over", "both", "none"])
        form.addRow("Output penalty:", self.gp_output_pen)
        self.gp_rts = QComboBox(); self.gp_rts.addItems(["vrs", "crs", "nirs", "ndrs"])
        form.addRow("RTS:", self.gp_rts)
        lay.addLayout(form)
        btn = QPushButton("Compute"); btn.clicked.connect(self._run_gp)
        lay.addWidget(btn)
        self.gp_out = QTextBrowser(); self.gp_out.setMinimumHeight(180)
        lay.addWidget(self.gp_out, 1)
        return w

    def _run_gp(self):
        from ...models.goal_programming import goal_programming_dea
        try:
            target_y = [s.value() for s in self.gp_t_out]
            target_x = [s.value() for s in self.gp_t_in]
            res = goal_programming_dea(
                self._X(), self._Y(), target_x, target_y,
                input_penalty=self.gp_input_pen.currentText(),
                output_penalty=self.gp_output_pen.currentText(),
                rts=self.gp_rts.currentText())
            if not res["feasible"]:
                self.gp_out.setHtml(f"<b>Infeasible:</b> {res['status']}")
                return
            html = (f"<b>Total weighted deviation: "
                    f"{res['total_deviation']:.3f}</b><br><br>"
                    "<table border=1 cellpadding=4><tr><th>Variable</th>"
                    "<th>Target</th><th>Achieved</th><th>Overshoot</th>"
                    "<th>Undershoot</th></tr>")
            for i, c in enumerate(self._inp):
                html += (f"<tr><td>{c}</td><td>{target_x[i]:.2f}</td>"
                          f"<td>{res['achieved_inputs'][i]:.2f}</td>"
                          f"<td>+{res['input_overshoot'][i]:.2f}</td>"
                          f"<td>-{res['input_undershoot'][i]:.2f}</td></tr>")
            for r, c in enumerate(self._out):
                html += (f"<tr><td>{c}</td><td>{target_y[r]:.2f}</td>"
                          f"<td>{res['achieved_outputs'][r]:.2f}</td>"
                          f"<td>+{res['output_overshoot'][r]:.2f}</td>"
                          f"<td>-{res['output_undershoot'][r]:.2f}</td></tr>")
            html += "</table>"
            self.gp_out.setHtml(html)
        except Exception as e:
            QMessageBox.critical(self, "Goal Programming failed", str(e))

    # --------------------------------------------------- imprecise DEA
    def _build_imprecise_tab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(10,10,10,10)
        lay.addWidget(QLabel(
            "<b>Imprecise DEA</b> (Cooper-Park-Yu 1999) &mdash; treat the data as "
            "intervals X ± p%, Y ± p% and report best/worst-case efficiency for "
            "each DMU. Robustness check for measurement error."))
        form = QFormLayout()
        self.id_pct = QDoubleSpinBox(); self.id_pct.setRange(0, 50); self.id_pct.setValue(10)
        self.id_pct.setSuffix(" %")
        form.addRow("Symmetric interval (±):", self.id_pct)
        self.id_orient = QComboBox(); self.id_orient.addItems(["input", "output"])
        form.addRow("Orientation:", self.id_orient)
        self.id_rts = QComboBox(); self.id_rts.addItems(["crs", "vrs", "nirs", "ndrs"])
        form.addRow("RTS:", self.id_rts)
        lay.addLayout(form)
        btn = QPushButton("Compute"); btn.clicked.connect(self._run_imprecise)
        lay.addWidget(btn)
        self.id_table = QTableView()
        self.id_mdl = DataFrameModel(); self.id_table.setModel(self.id_mdl)
        self.id_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(self.id_table, 1)
        return w

    def _run_imprecise(self):
        from ...models.imprecise import imprecise_dea
        pct = self.id_pct.value() / 100.0
        try:
            X = self._X(); Y = self._Y()
            res = imprecise_dea(X * (1 - pct), X * (1 + pct),
                                  Y * (1 - pct), Y * (1 + pct),
                                  rts=self.id_rts.currentText(),
                                  orientation=self.id_orient.currentText(),
                                  dmu_names=self._dmus)
            df = pd.DataFrame({
                "DMU":            self._dmus,
                "eff_low":        res["efficiency_low"],
                "eff_high":       res["efficiency_high"],
                "eff_mid":        res["efficiency_mid"],
                "eff_range":      res["efficiency_range"],
            })
            self.id_mdl.setDataFrame(df.round(4))
        except Exception as e:
            QMessageBox.critical(self, "Imprecise DEA failed", str(e))

    # --------------------------------------------------- conditional efficiency
    def _build_conditional_tab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(10,10,10,10)
        lay.addWidget(QLabel(
            "<b>Conditional efficiency</b> (Daraio-Simar 2005) &mdash; condition the "
            "frontier on environmental variables Z (e.g. region, urbanity). "
            "Disentangles managerial inefficiency from environmental disadvantage."))
        form = QFormLayout()
        # Pick Z column(s)
        self.cond_z = QListWidget()
        self.cond_z.setSelectionMode(QListWidget.MultiSelection)
        self.cond_z.setMaximumHeight(120)
        for c in self._df.columns:
            if c not in self._inp + self._out + [self._dmu_col]:
                self.cond_z.addItem(QListWidgetItem(c))
        form.addRow("Environment Z column(s):", self.cond_z)
        self.cond_method = QComboBox()
        self.cond_method.addItems(["order_m", "order_alpha"])
        form.addRow("Method:", self.cond_method)
        self.cond_m = QSpinBox(); self.cond_m.setRange(2, 200); self.cond_m.setValue(20)
        form.addRow("m (order_m):", self.cond_m)
        self.cond_alpha = QDoubleSpinBox(); self.cond_alpha.setRange(0.01, 1.0)
        self.cond_alpha.setSingleStep(0.05); self.cond_alpha.setValue(0.95)
        form.addRow("alpha (order_alpha):", self.cond_alpha)
        self.cond_kernel = QComboBox(); self.cond_kernel.addItems(["gaussian", "epanechnikov"])
        form.addRow("Kernel:", self.cond_kernel)
        self.cond_orient = QComboBox(); self.cond_orient.addItems(["input", "output"])
        form.addRow("Orientation:", self.cond_orient)
        lay.addLayout(form)
        btn = QPushButton("Compute"); btn.clicked.connect(self._run_conditional)
        lay.addWidget(btn)
        self.cond_table = QTableView()
        self.cond_mdl = DataFrameModel(); self.cond_table.setModel(self.cond_mdl)
        self.cond_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(self.cond_table, 1)
        return w

    def _run_conditional(self):
        from ...models.probabilistic import (conditional_order_m,
                                                conditional_order_alpha)
        z_cols = [it.text() for it in self.cond_z.selectedItems()]
        if not z_cols:
            QMessageBox.information(self, "Conditional efficiency",
                "Select at least one environment column."); return
        Z = self._df[z_cols].to_numpy(float)
        try:
            if self.cond_method.currentText() == "order_m":
                res = conditional_order_m(self._X(), self._Y(), Z,
                                            m=int(self.cond_m.value()), B=200,
                                            kernel=self.cond_kernel.currentText(),
                                            orientation=self.cond_orient.currentText(),
                                            random_state=0)
            else:
                res = conditional_order_alpha(self._X(), self._Y(), Z,
                                                alpha=float(self.cond_alpha.value()),
                                                kernel=self.cond_kernel.currentText(),
                                                orientation=self.cond_orient.currentText())
            df = pd.DataFrame({
                "DMU":          self._dmus,
                "efficiency":   res.efficiency,
                "n_peers":      res.extra["n_peers"],
            })
            self.cond_mdl.setDataFrame(df.round(4))
        except Exception as e:
            QMessageBox.critical(self, "Conditional efficiency failed", str(e))

    # --------------------------------------------------- DEA hypothesis tests
    def _build_tests_tab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(10,10,10,10)
        lay.addWidget(QLabel(
            "<b>DEA hypothesis tests</b> &mdash; formal statistical tests for returns "
            "to scale (CRS vs VRS) and for technological equivalence between groups."))

        # ---- RTS
        rts_box = QGroupBox("Returns-to-scale test (CRS vs VRS)")
        rts_lay = QFormLayout(rts_box)
        self.t_rts_method = QComboBox()
        self.t_rts_method.addItems(["banker (F-test, exponential)",
                                       "banker (F-test, half-normal)",
                                       "simar-wilson bootstrap"])
        rts_lay.addRow("Method:", self.t_rts_method)
        btn1 = QPushButton("Run RTS test"); btn1.clicked.connect(self._run_rts_test)
        rts_lay.addRow(btn1)
        self.t_rts_out = QTextBrowser(); self.t_rts_out.setMaximumHeight(150)
        rts_lay.addRow(self.t_rts_out)
        lay.addWidget(rts_box)

        # ---- group test
        grp_box = QGroupBox("Group equivalence test")
        grp_lay = QFormLayout(grp_box)
        self.t_grp_col = QComboBox()
        for c in self._df.columns:
            if c not in self._inp + self._out + [self._dmu_col]:
                self.t_grp_col.addItem(c)
        grp_lay.addRow("Group column:", self.t_grp_col)
        self.t_grp_method = QComboBox()
        self.t_grp_method.addItems(["banker F-test", "Kolmogorov-Smirnov",
                                       "Mann-Whitney U", "Li density"])
        grp_lay.addRow("Method:", self.t_grp_method)
        btn2 = QPushButton("Run group test"); btn2.clicked.connect(self._run_group_test)
        grp_lay.addRow(btn2)
        self.t_grp_out = QTextBrowser(); self.t_grp_out.setMaximumHeight(180)
        grp_lay.addRow(self.t_grp_out)
        lay.addWidget(grp_box)

        lay.addStretch(1)
        return w

    def _run_rts_test(self):
        from ...stats.dea_tests import banker_rts_test, simar_wilson_rts_test
        method = self.t_rts_method.currentIndex()
        try:
            if method == 0:
                res = banker_rts_test(self._X(), self._Y(),
                                        distribution="exponential")
            elif method == 1:
                res = banker_rts_test(self._X(), self._Y(),
                                        distribution="half-normal")
            else:
                res = simar_wilson_rts_test(self._X(), self._Y(),
                                              B=50, random_state=0)
            html = (f"<b>{res['test']}</b><br>"
                    f"H0: {res['H0']} &nbsp;&nbsp; H1: {res['H1']}<br>"
                    f"statistic = {res['statistic']:.4f}<br>"
                    f"p-value = <b>{res['p_value']:.4g}</b><br>"
                    f"reject H0 at 5%? <b>{res['reject_at_5pct']}</b>")
            self.t_rts_out.setHtml(html)
        except Exception as e:
            QMessageBox.critical(self, "RTS test failed", str(e))

    def _run_group_test(self):
        from ...stats.dea_tests import (banker_group_test, ks_efficiency_test,
                                            mannwhitney_efficiency_test,
                                            li_density_test)
        from ...models.radial import bcc
        col = self.t_grp_col.currentText()
        if not col:
            QMessageBox.information(self, "Group test",
                "Pick a group column first."); return
        groups = self._df[col].astype(str).to_numpy()
        method = self.t_grp_method.currentIndex()
        try:
            if method == 0:
                res = banker_group_test(self._X(), self._Y(), groups,
                                          model="bcc")
                html = f"<b>{res['test']}</b><br><br>"
                for g, info in res["groups"].items():
                    html += (f"<b>{g}</b>: n={info['n']}, "
                              f"T={info['statistic']:.3f}, "
                              f"p={info['p_value']:.4g}<br>")
                html += f"<br>Reject H0 (any group)? <b>{res['reject_at_5pct']}</b>"
            elif method == 1:
                res = ks_efficiency_test(self._X(), self._Y(), groups, model="bcc")
                html = (f"<b>{res['test']}</b><br>"
                        f"D = {res['statistic']:.4f}, "
                        f"p = <b>{res['p_value']:.4g}</b><br>"
                        f"reject H0 at 5%? <b>{res['reject_at_5pct']}</b>")
            elif method == 2:
                res = mannwhitney_efficiency_test(self._X(), self._Y(), groups,
                                                    model="bcc")
                html = (f"<b>{res['test']}</b><br>"
                        f"U = {res['statistic']:.4f}, "
                        f"p = <b>{res['p_value']:.4g}</b><br>"
                        f"reject H0 at 5%? <b>{res['reject_at_5pct']}</b>")
            else:
                # Li density on per-group BCC efficiencies
                bcc_eff = bcc(self._X(), self._Y(),
                                orientation="input").efficiency
                gset = sorted(set(groups.tolist()))
                if len(gset) != 2:
                    QMessageBox.information(self, "Li density",
                        "Li density test requires exactly 2 groups."); return
                e1 = bcc_eff[groups == gset[0]]
                e2 = bcc_eff[groups == gset[1]]
                res = li_density_test(e1, e2, B=200, random_state=0)
                html = (f"<b>{res['test']}</b><br>"
                        f"groups: {gset[0]}, {gset[1]}<br>"
                        f"I = {res['statistic']:.4f}, "
                        f"p = <b>{res['p_value']:.4g}</b><br>"
                        f"reject H0 at 5%? <b>{res['reject_at_5pct']}</b>")
            self.t_grp_out.setHtml(html)
        except Exception as e:
            QMessageBox.critical(self, "Group test failed", str(e))


__all__ = ["AdvancedModelsDialog"]
