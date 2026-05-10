"""Dialog for inspecting and filling missing values in the loaded dataset."""
from __future__ import annotations
from typing import Optional, List
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QComboBox, QSpinBox,
    QPushButton, QDialogButtonBox, QLabel, QTableView, QHeaderView,
    QFrame, QMessageBox, QTableWidget, QTableWidgetItem, QGroupBox,
    QStackedWidget, QWidget, QDoubleSpinBox, QListWidget, QListWidgetItem,
)

from .results_table import DataFrameModel
from ...impute import (missing_summary, impute_auto, ImputationReport)
from ...impute.auto import METHODS


# Friendly names for the method dropdown
METHOD_LABELS = {
    "mean":         "Mean (column average)",
    "median":       "Median (column middle value)",
    "constant":     "Constant value",
    "group_mean":   "Group mean (within group)",
    "knn":          "K-Nearest Neighbours",
    "iterative":    "Iterative MICE (multivariate)",
    "regression":   "Regression (predict from other cols)",
    "drop":         "Drop rows with NaN",
    "panel_ffill":  "Panel: forward-fill within DMU",
    "panel_bfill":  "Panel: backward-fill within DMU",
    "panel_linear": "Panel: linear interpolation within DMU",
    "panel_mean":   "Panel: within-DMU mean across time",
}


class ImputationDialog(QDialog):
    """Inspect missing values, pick a method, preview & apply."""

    def __init__(self, df: pd.DataFrame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Missing values - imputation")
        self.resize(940, 720)
        self._df_in = df.copy()
        self._df_out: Optional[pd.DataFrame] = None
        self._report: Optional[ImputationReport] = None
        self._build()
        self._refresh_summary()

    # --------------------------------------------------- public accessors
    def result_df(self) -> Optional[pd.DataFrame]:
        return self._df_out

    def report(self) -> Optional[ImputationReport]:
        return self._report

    # --------------------------------------------------- UI
    def _build(self):
        outer = QVBoxLayout(self); outer.setSpacing(10)

        # Top: missing-value summary
        top = QGroupBox("Missing-value summary")
        tl = QVBoxLayout(top); tl.setContentsMargins(12, 16, 12, 10)
        self.tbl_summary = QTableView(); self.tbl_summary.setSortingEnabled(True)
        self.mdl_summary = DataFrameModel(); self.tbl_summary.setModel(self.mdl_summary)
        self.tbl_summary.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self.tbl_summary.setMaximumHeight(180)
        tl.addWidget(self.tbl_summary)
        outer.addWidget(top)

        # Method picker + parameters
        cfg = QGroupBox("Imputation method")
        cl = QFormLayout(cfg); cl.setContentsMargins(12, 16, 12, 10); cl.setSpacing(8)
        self.cb_method = QComboBox()
        for m in METHODS:
            self.cb_method.addItem(METHOD_LABELS.get(m, m), m)
        self.cb_method.currentIndexChanged.connect(self._on_method_changed)
        cl.addRow("Method:", self.cb_method)

        # Stacked params per method
        self.stack = QStackedWidget()
        # 0: no-params (mean / median / panel_mean)
        self._page_none = QLabel("No additional parameters.")
        self._page_none.setProperty("role", "hint")
        self.stack.addWidget(self._page_none)
        # 1: constant value
        p_const = QWidget(); pl = QFormLayout(p_const)
        self.sp_constant = QDoubleSpinBox()
        self.sp_constant.setRange(-1e12, 1e12); self.sp_constant.setDecimals(4); self.sp_constant.setValue(0.0)
        pl.addRow("Constant value:", self.sp_constant)
        self.stack.addWidget(p_const)
        # 2: group_mean (group_col)
        p_grp = QWidget(); pgl = QFormLayout(p_grp)
        self.cb_group_col = QComboBox()
        pgl.addRow("Group column:", self.cb_group_col)
        self.stack.addWidget(p_grp)
        # 3: KNN
        p_knn = QWidget(); kl = QFormLayout(p_knn)
        self.sp_knn = QSpinBox(); self.sp_knn.setRange(1, 50); self.sp_knn.setValue(5)
        kl.addRow("Neighbours (k):", self.sp_knn)
        self.cb_knn_w = QComboBox(); self.cb_knn_w.addItems(["uniform", "distance"])
        kl.addRow("Weights:", self.cb_knn_w)
        self.stack.addWidget(p_knn)
        # 4: iterative
        p_it = QWidget(); il = QFormLayout(p_it)
        self.sp_iter = QSpinBox(); self.sp_iter.setRange(1, 100); self.sp_iter.setValue(10)
        il.addRow("Max iterations:", self.sp_iter)
        self.stack.addWidget(p_it)
        # 5: regression
        p_reg = QWidget(); rl = QFormLayout(p_reg)
        self.cb_reg_target = QComboBox()
        rl.addRow("Target column:", self.cb_reg_target)
        self.cb_reg_model = QComboBox()
        self.cb_reg_model.addItems(["ridge", "linear", "random_forest"])
        rl.addRow("Model:", self.cb_reg_model)
        self.stack.addWidget(p_reg)
        # 6: panel
        p_pan = QWidget(); pl = QFormLayout(p_pan)
        self.cb_dmu_col = QComboBox()
        pl.addRow("DMU column:", self.cb_dmu_col)
        self.cb_time_col = QComboBox()
        pl.addRow("Time column:", self.cb_time_col)
        self.stack.addWidget(p_pan)
        cl.addRow(self.stack)

        # Column scope
        self.cb_scope = QComboBox()
        self.cb_scope.addItems(["All numeric columns",
                                  "Only columns with missing values",
                                  "Custom selection..."])
        self.cb_scope.currentIndexChanged.connect(self._on_scope_changed)
        cl.addRow("Apply to:", self.cb_scope)

        self.lst_columns = QListWidget()
        self.lst_columns.setSelectionMode(QListWidget.MultiSelection)
        self.lst_columns.setMaximumHeight(120)
        self.lst_columns.hide()
        for c in self._df_in.select_dtypes(include="number").columns:
            self.lst_columns.addItem(QListWidgetItem(c))
        cl.addRow("", self.lst_columns)
        outer.addWidget(cfg)

        # Action row
        act_row = QHBoxLayout()
        self.btn_preview = QPushButton("Preview")
        self.btn_preview.clicked.connect(self._do_preview)
        act_row.addWidget(self.btn_preview)
        self.lbl_status = QLabel(""); self.lbl_status.setProperty("role", "subtitle")
        act_row.addWidget(self.lbl_status); act_row.addStretch(1)
        outer.addLayout(act_row)

        # Preview area
        prev = QGroupBox("Preview (first 200 rows of result)")
        pl2 = QVBoxLayout(prev); pl2.setContentsMargins(8, 12, 8, 8)
        self.tbl_preview = QTableView(); self.tbl_preview.setSortingEnabled(True)
        self.mdl_preview = DataFrameModel(); self.tbl_preview.setModel(self.mdl_preview)
        self.tbl_preview.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        pl2.addWidget(self.tbl_preview)
        outer.addWidget(prev, 1)

        # OK / Cancel
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Apply and use")
        bb.accepted.connect(self._on_accept)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)

        # Populate column dropdowns
        all_cols = list(self._df_in.columns)
        num_cols = list(self._df_in.select_dtypes(include="number").columns)
        for cb in (self.cb_group_col, self.cb_dmu_col, self.cb_time_col):
            cb.addItems(all_cols)
        self.cb_reg_target.addItems(num_cols)

        self._on_method_changed(0)

    # --------------------------------------------------- handlers
    def _refresh_summary(self):
        s = missing_summary(self._df_in)
        self.mdl_summary.setDataFrame(s)
        n_total = int(s["n_missing"].sum())
        self.lbl_status.setText(
            f"{n_total} missing cells across {len(self._df_in)} rows / "
            f"{len(self._df_in.columns)} columns")

    def _on_method_changed(self, _idx: int):
        m = self.cb_method.currentData()
        # Map method to stacked-widget page
        page_map = {
            "mean": 0, "median": 0, "drop": 0, "panel_mean": 0,
            "constant": 1,
            "group_mean": 2,
            "knn": 3,
            "iterative": 4,
            "regression": 5,
            "panel_ffill": 6, "panel_bfill": 6, "panel_linear": 6,
        }
        self.stack.setCurrentIndex(page_map.get(m, 0))

    def _on_scope_changed(self, idx: int):
        self.lst_columns.setVisible(idx == 2)

    def _selected_columns(self) -> Optional[List[str]]:
        idx = self.cb_scope.currentIndex()
        num = list(self._df_in.select_dtypes(include="number").columns)
        if idx == 0:
            return None  # all numeric
        if idx == 1:
            return [c for c in num if self._df_in[c].isna().any()]
        # custom
        sel = [it.text() for it in self.lst_columns.selectedItems()]
        return sel or None

    def _do_preview(self):
        m = self.cb_method.currentData()
        cols = self._selected_columns()
        kw = {}
        if m == "constant":
            kw["value"] = float(self.sp_constant.value())
        elif m == "group_mean":
            kw["group_col"] = self.cb_group_col.currentText()
        elif m == "knn":
            kw["n_neighbors"] = int(self.sp_knn.value())
            kw["weights"] = self.cb_knn_w.currentText()
        elif m == "iterative":
            kw["max_iter"] = int(self.sp_iter.value())
        elif m == "regression":
            kw["target"] = self.cb_reg_target.currentText()
            kw["model"] = self.cb_reg_model.currentText()
        elif m in ("panel_ffill", "panel_bfill", "panel_linear"):
            kw["dmu_col"] = self.cb_dmu_col.currentText()
            kw["time_col"] = self.cb_time_col.currentText()
        elif m == "panel_mean":
            kw["dmu_col"] = self.cb_dmu_col.currentText()

        try:
            out, rep = impute_auto(self._df_in, m, columns=cols, **kw)
        except Exception as e:
            QMessageBox.critical(self, "Imputation failed", str(e)); return
        self._df_out = out
        self._report = rep
        self.mdl_preview.setDataFrame(out.head(200))
        # Build status message
        if rep.method == "drop":
            msg = (f"Dropped {rep.n_rows_dropped} rows "
                   f"({len(self._df_in)} -> {len(out)}).")
        else:
            msg = (f"Method '{rep.method}': filled {rep.n_imputed} cells "
                   f"across {len([c for c, n in rep.n_imputed_per_column.items() if n > 0])} "
                   f"column(s).")
        n_remaining = int(out.isna().sum().sum())
        if n_remaining:
            msg += f" {n_remaining} NaN cells remain."
        self.lbl_status.setText(msg)

    def _on_accept(self):
        if self._df_out is None:
            self._do_preview()
            if self._df_out is None:
                return
        self.accept()
