"""Preprocessing tab: missing-value imputation, negative-value handling
and general variable transformations.

Layout:
* Top banner shows the current dataset's missing/negative status and a
  quick recommendation.
* Sub-tabs:
    1. Missing values
    2. Negative values
    3. Manual transformations
* History card lists every step that has been applied to the working copy.
* "Use this dataset" button commits the working copy back to the main app.
"""
from __future__ import annotations
from typing import Optional, Callable, List
import pandas as pd

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QComboBox, QLineEdit,
    QSpinBox, QDoubleSpinBox, QPushButton, QLabel, QTableView, QHeaderView,
    QFrame, QMessageBox, QGroupBox, QStackedWidget, QListWidget,
    QListWidgetItem, QTabWidget, QTextBrowser, QCheckBox,
)

from .results_table import DataFrameModel
from ...impute import (missing_summary, impute_auto)
from ...impute.auto import METHODS as IMP_METHODS
from ...preprocess import (
    negative_summary, translate_to_positive, shift_by_constant,
    absolute_values, sign_split, drop_negative_columns, drop_negative_rows,
    transform_log, transform_sqrt, transform_standardize,
    transform_normalize, transform_winsorize, apply_expression,
    PreprocessPipeline,
)


_IMP_LABELS = {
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


class PreprocessTab(QWidget):
    """A self-contained widget. Hosts a working copy of the dataset and
    emits ``data_committed`` when the user accepts the result.
    """

    data_committed = Signal(object, list)  # (DataFrame, list[step-dicts])

    def __init__(self, parent=None):
        super().__init__(parent)
        self._df_orig: Optional[pd.DataFrame] = None
        self._df: Optional[pd.DataFrame] = None
        self._pipeline = PreprocessPipeline()
        self._build()

    # =========================================================== public API
    def set_dataframe(self, df: Optional[pd.DataFrame]):
        """Load a dataset and reset history."""
        self._df_orig = df.copy() if df is not None else None
        self._df = df.copy() if df is not None else None
        self._pipeline = PreprocessPipeline()
        self._refresh_all()

    def needs_attention(self) -> bool:
        """True if the *current* dataset has missing or negative values."""
        if self._df is None or self._df.empty:
            return False
        num = self._df.select_dtypes(include="number")
        if num.empty:
            return False
        if num.isna().any().any():
            return True
        if (num < 0).any().any():
            return True
        return False

    # =========================================================== UI
    def _build(self):
        outer = QVBoxLayout(self); outer.setSpacing(10); outer.setContentsMargins(12, 12, 12, 12)

        # Banner
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet(
            "QLabel { padding: 10px 14px; border-radius: 6px;"
            "         background: #FFF7E6; color: #4A3700;"
            "         border: 1px solid #FFE4A6; }")
        self.banner.hide()
        outer.addWidget(self.banner)

        # Two-column layout: sub-tabs on the left, history+preview on the right
        body = QHBoxLayout(); body.setSpacing(10)
        outer.addLayout(body, 1)

        # ===== LEFT: sub-tabs
        left_card = QFrame(); left_card.setProperty("card", True)
        left = QVBoxLayout(left_card); left.setContentsMargins(10, 10, 10, 10)
        self.subtabs = QTabWidget()
        self.subtabs.addTab(self._build_missing_subtab(), "Missing values")
        self.subtabs.addTab(self._build_negative_subtab(), "Negative values")
        self.subtabs.addTab(self._build_transform_subtab(), "Manual transform")
        left.addWidget(self.subtabs)
        body.addWidget(left_card, 5)

        # ===== RIGHT: summary, history, preview
        right_card = QFrame(); right_card.setProperty("card", True)
        right = QVBoxLayout(right_card); right.setContentsMargins(10, 10, 10, 10)

        right.addWidget(QLabel("<b>Working dataset</b>"))
        # Diagnostics summaries side by side
        diag = QHBoxLayout()
        diag_left = QVBoxLayout()
        diag_left.addWidget(QLabel("Missing values"))
        self.tbl_miss = QTableView(); self.tbl_miss.setSortingEnabled(True)
        self.mdl_miss = DataFrameModel(); self.tbl_miss.setModel(self.mdl_miss)
        self.tbl_miss.setMaximumHeight(140)
        self.tbl_miss.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        diag_left.addWidget(self.tbl_miss)
        diag.addLayout(diag_left)
        diag_right = QVBoxLayout()
        diag_right.addWidget(QLabel("Negative values"))
        self.tbl_neg = QTableView(); self.tbl_neg.setSortingEnabled(True)
        self.mdl_neg = DataFrameModel(); self.tbl_neg.setModel(self.mdl_neg)
        self.tbl_neg.setMaximumHeight(140)
        self.tbl_neg.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        diag_right.addWidget(self.tbl_neg)
        diag.addLayout(diag_right)
        right.addLayout(diag)

        right.addWidget(QLabel("<b>Step history</b>"))
        self.tbl_hist = QTableView()
        self.mdl_hist = DataFrameModel(); self.tbl_hist.setModel(self.mdl_hist)
        self.tbl_hist.setMaximumHeight(120)
        self.tbl_hist.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        right.addWidget(self.tbl_hist)
        hist_btns = QHBoxLayout()
        self.btn_undo = QPushButton("Undo last step")
        self.btn_undo.setProperty("secondary", True)
        self.btn_undo.clicked.connect(self._undo_last)
        hist_btns.addWidget(self.btn_undo)
        self.btn_reset = QPushButton("Reset to original")
        self.btn_reset.setProperty("secondary", True)
        self.btn_reset.clicked.connect(self._reset_all)
        hist_btns.addWidget(self.btn_reset)
        hist_btns.addStretch(1)
        right.addLayout(hist_btns)

        right.addWidget(QLabel("<b>Preview</b>"))
        self.tbl_prev = QTableView(); self.tbl_prev.setSortingEnabled(True)
        self.mdl_prev = DataFrameModel(); self.tbl_prev.setModel(self.mdl_prev)
        self.tbl_prev.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        right.addWidget(self.tbl_prev, 1)

        commit_row = QHBoxLayout()
        commit_row.addStretch(1)
        self.lbl_status = QLabel("")
        commit_row.addWidget(self.lbl_status)
        self.btn_skip = QPushButton("Skip (use original)")
        self.btn_skip.setProperty("secondary", True)
        self.btn_skip.clicked.connect(self._on_skip)
        commit_row.addWidget(self.btn_skip)
        self.btn_commit = QPushButton("Use this dataset")
        self.btn_commit.clicked.connect(self._on_commit)
        commit_row.addWidget(self.btn_commit)
        right.addLayout(commit_row)

        body.addWidget(right_card, 7)

    # ---------- sub-tab: Missing values ----------
    def _build_missing_subtab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(QLabel(
            "<b>Imputation methods</b> &mdash; replace NaN cells in your data."))

        form = QFormLayout()
        self.cb_imp_method = QComboBox()
        for m in IMP_METHODS:
            self.cb_imp_method.addItem(_IMP_LABELS.get(m, m), m)
        self.cb_imp_method.currentIndexChanged.connect(self._on_imp_method_changed)
        form.addRow("Method:", self.cb_imp_method)

        self.imp_stack = QStackedWidget()
        # 0: no params
        p0 = QLabel("No additional parameters."); p0.setProperty("role", "hint")
        self.imp_stack.addWidget(p0)
        # 1: constant
        p1 = QWidget(); l1 = QFormLayout(p1)
        self.imp_const = QDoubleSpinBox(); self.imp_const.setRange(-1e12, 1e12)
        self.imp_const.setDecimals(4); self.imp_const.setValue(0.0)
        l1.addRow("Constant value:", self.imp_const)
        self.imp_stack.addWidget(p1)
        # 2: group_mean
        p2 = QWidget(); l2 = QFormLayout(p2)
        self.imp_group_col = QComboBox(); l2.addRow("Group column:", self.imp_group_col)
        self.imp_stack.addWidget(p2)
        # 3: knn
        p3 = QWidget(); l3 = QFormLayout(p3)
        self.imp_knn_k = QSpinBox(); self.imp_knn_k.setRange(1, 50); self.imp_knn_k.setValue(5)
        l3.addRow("Neighbours (k):", self.imp_knn_k)
        self.imp_knn_w = QComboBox(); self.imp_knn_w.addItems(["uniform", "distance"])
        l3.addRow("Weights:", self.imp_knn_w)
        self.imp_stack.addWidget(p3)
        # 4: iterative
        p4 = QWidget(); l4 = QFormLayout(p4)
        self.imp_iter = QSpinBox(); self.imp_iter.setRange(1, 100); self.imp_iter.setValue(10)
        l4.addRow("Max iterations:", self.imp_iter)
        self.imp_stack.addWidget(p4)
        # 5: regression
        p5 = QWidget(); l5 = QFormLayout(p5)
        self.imp_reg_target = QComboBox(); l5.addRow("Target column:", self.imp_reg_target)
        self.imp_reg_model = QComboBox()
        self.imp_reg_model.addItems(["ridge", "linear", "random_forest"])
        l5.addRow("Model:", self.imp_reg_model)
        self.imp_stack.addWidget(p5)
        # 6: panel
        p6 = QWidget(); l6 = QFormLayout(p6)
        self.imp_dmu = QComboBox(); l6.addRow("DMU column:", self.imp_dmu)
        self.imp_time = QComboBox(); l6.addRow("Time column:", self.imp_time)
        self.imp_stack.addWidget(p6)
        form.addRow(self.imp_stack)
        lay.addLayout(form)

        self.btn_apply_imp = QPushButton("Apply imputation")
        self.btn_apply_imp.clicked.connect(self._apply_imputation)
        lay.addWidget(self.btn_apply_imp)
        lay.addStretch(1)
        return w

    # ---------- sub-tab: Negative values ----------
    def _build_negative_subtab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(QLabel(
            "<b>Methods for negative values.</b> Classical CCR/BCC/SBM "
            "require non-negative inputs and outputs. RDM and modified "
            "SBM (Model tab) handle negatives natively - if you prefer "
            "those, no preprocessing is needed here."))

        form = QFormLayout()
        self.cb_neg_method = QComboBox()
        self.cb_neg_method.addItems([
            "translate_to_positive  (x - min + eps; per column)",
            "shift_by_constant      (add the same value to all)",
            "absolute_values        (|x|; collapses sign)",
            "sign_split             (split into x_pos, x_neg)",
            "drop_negative_columns  (remove cols with any negative)",
            "drop_negative_rows     (remove rows with any negative)",
        ])
        self.cb_neg_method.currentIndexChanged.connect(self._on_neg_method_changed)
        form.addRow("Method:", self.cb_neg_method)

        self.neg_stack = QStackedWidget()
        # 0: translate (eps + only_if_negative)
        n0 = QWidget(); ln = QFormLayout(n0)
        self.neg_eps = QDoubleSpinBox(); self.neg_eps.setRange(0, 1e6)
        self.neg_eps.setDecimals(4); self.neg_eps.setValue(1.0)
        ln.addRow("epsilon:", self.neg_eps)
        self.neg_only_if_neg = QCheckBox("only translate columns that have negatives")
        self.neg_only_if_neg.setChecked(True)
        ln.addRow("", self.neg_only_if_neg)
        self.neg_stack.addWidget(n0)
        # 1: shift
        n1 = QWidget(); l1 = QFormLayout(n1)
        self.neg_shift = QDoubleSpinBox(); self.neg_shift.setRange(-1e12, 1e12)
        self.neg_shift.setDecimals(4); self.neg_shift.setValue(100.0)
        l1.addRow("shift value:", self.neg_shift)
        self.neg_stack.addWidget(n1)
        # 2: absolute (no params)
        n2 = QLabel("No params. WARNING: |x| treats deficits and surpluses identically.")
        n2.setProperty("role", "hint"); n2.setWordWrap(True)
        self.neg_stack.addWidget(n2)
        # 3: sign-split
        n3 = QLabel("Each chosen column is replaced by two non-negative parts: "
                     "<i>name_pos</i> and <i>name_neg</i>.")
        n3.setWordWrap(True); n3.setProperty("role", "hint")
        self.neg_stack.addWidget(n3)
        # 4: drop columns
        n4 = QLabel("Drops every numeric column whose minimum value is < 0.")
        n4.setWordWrap(True); n4.setProperty("role", "hint")
        self.neg_stack.addWidget(n4)
        # 5: drop rows
        n5 = QLabel("Drops rows where any of the selected columns is negative.")
        n5.setWordWrap(True); n5.setProperty("role", "hint")
        self.neg_stack.addWidget(n5)
        form.addRow(self.neg_stack)

        # Column scope
        self.cb_neg_scope = QComboBox()
        self.cb_neg_scope.addItems(["All numeric columns",
                                      "Only columns with negatives",
                                      "Custom selection..."])
        self.cb_neg_scope.currentIndexChanged.connect(self._on_neg_scope_changed)
        form.addRow("Apply to:", self.cb_neg_scope)
        self.lst_neg_cols = QListWidget()
        self.lst_neg_cols.setSelectionMode(QListWidget.MultiSelection)
        self.lst_neg_cols.setMaximumHeight(120); self.lst_neg_cols.hide()
        form.addRow("", self.lst_neg_cols)

        lay.addLayout(form)
        self.btn_apply_neg = QPushButton("Apply method")
        self.btn_apply_neg.clicked.connect(self._apply_negative)
        lay.addWidget(self.btn_apply_neg)
        lay.addStretch(1)
        return w

    # ---------- sub-tab: Manual transformations ----------
    def _build_transform_subtab(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(QLabel(
            "<b>Variable transformations.</b> Reshape the distribution of "
            "a column - typical uses: log/sqrt to compress, standardize for "
            "composite indicators, custom expression for anything else."))

        form = QFormLayout()
        self.cb_tr_method = QComboBox()
        self.cb_tr_method.addItems([
            "log(x + shift)",
            "sqrt(x)",
            "standardize  (z-score)",
            "normalize    (min-max or maxdiv)",
            "winsorize    (clip at quantiles)",
            "custom expression",
        ])
        self.cb_tr_method.currentIndexChanged.connect(self._on_tr_method_changed)
        form.addRow("Method:", self.cb_tr_method)

        self.tr_stack = QStackedWidget()
        # 0: log
        t0 = QWidget(); l0 = QFormLayout(t0)
        self.tr_log_base = QComboBox(); self.tr_log_base.addItems(["e", "10", "2"])
        l0.addRow("base:", self.tr_log_base)
        self.tr_log_shift = QDoubleSpinBox(); self.tr_log_shift.setRange(0, 1e9)
        self.tr_log_shift.setDecimals(4); self.tr_log_shift.setValue(0.0)
        l0.addRow("shift:", self.tr_log_shift)
        self.tr_stack.addWidget(t0)
        # 1: sqrt (no params)
        t1 = QLabel("No params. Requires non-negative input.")
        t1.setProperty("role", "hint"); self.tr_stack.addWidget(t1)
        # 2: standardize
        t2 = QLabel("Centres and scales each column to mean 0, std 1. "
                     "Result is signed - use rdm/modified_sbm downstream.")
        t2.setWordWrap(True); t2.setProperty("role", "hint")
        self.tr_stack.addWidget(t2)
        # 3: normalize
        t3 = QWidget(); l3 = QFormLayout(t3)
        self.tr_norm_method = QComboBox()
        self.tr_norm_method.addItems(["minmax", "maxdiv"])
        l3.addRow("method:", self.tr_norm_method)
        self.tr_norm_eps = QDoubleSpinBox(); self.tr_norm_eps.setRange(0, 10)
        self.tr_norm_eps.setDecimals(4); self.tr_norm_eps.setValue(0.0)
        l3.addRow("eps (for minmax):", self.tr_norm_eps)
        self.tr_stack.addWidget(t3)
        # 4: winsorize
        t4 = QWidget(); l4 = QFormLayout(t4)
        self.tr_win_lo = QDoubleSpinBox(); self.tr_win_lo.setRange(0, 0.5)
        self.tr_win_lo.setDecimals(4); self.tr_win_lo.setValue(0.01)
        l4.addRow("lower quantile:", self.tr_win_lo)
        self.tr_win_hi = QDoubleSpinBox(); self.tr_win_hi.setRange(0.5, 1.0)
        self.tr_win_hi.setDecimals(4); self.tr_win_hi.setValue(0.99)
        l4.addRow("upper quantile:", self.tr_win_hi)
        self.tr_stack.addWidget(t4)
        # 5: custom
        t5 = QWidget(); l5 = QFormLayout(t5)
        self.tr_expr_col = QComboBox(); l5.addRow("Source column:", self.tr_expr_col)
        self.tr_expr_text = QLineEdit("x + 100")
        self.tr_expr_text.setPlaceholderText("e.g. np.log1p(x), x**2, np.where(x<0, 0, x)")
        l5.addRow("Expression (uses x, np):", self.tr_expr_text)
        self.tr_expr_new = QLineEdit()
        self.tr_expr_new.setPlaceholderText("(leave blank to overwrite source)")
        l5.addRow("New column name:", self.tr_expr_new)
        self.tr_stack.addWidget(t5)
        form.addRow(self.tr_stack)

        # Column scope (for non-custom methods)
        self.cb_tr_scope = QComboBox()
        self.cb_tr_scope.addItems(["All numeric columns",
                                     "Custom selection..."])
        self.cb_tr_scope.currentIndexChanged.connect(self._on_tr_scope_changed)
        form.addRow("Apply to:", self.cb_tr_scope)
        self.lst_tr_cols = QListWidget()
        self.lst_tr_cols.setSelectionMode(QListWidget.MultiSelection)
        self.lst_tr_cols.setMaximumHeight(120); self.lst_tr_cols.hide()
        form.addRow("", self.lst_tr_cols)

        lay.addLayout(form)
        self.btn_apply_tr = QPushButton("Apply transformation")
        self.btn_apply_tr.clicked.connect(self._apply_transform)
        lay.addWidget(self.btn_apply_tr)
        lay.addStretch(1)
        return w

    # ============================================== handlers
    def _on_imp_method_changed(self, _idx: int):
        m = self.cb_imp_method.currentData()
        page = {"mean":0,"median":0,"drop":0,"panel_mean":0,
                "constant":1,"group_mean":2,"knn":3,"iterative":4,
                "regression":5,"panel_ffill":6,"panel_bfill":6,"panel_linear":6
                }.get(m, 0)
        self.imp_stack.setCurrentIndex(page)

    def _on_neg_method_changed(self, idx: int):
        self.neg_stack.setCurrentIndex(idx)

    def _on_neg_scope_changed(self, idx: int):
        self.lst_neg_cols.setVisible(idx == 2)

    def _on_tr_method_changed(self, idx: int):
        self.tr_stack.setCurrentIndex(idx)
        # The "custom expression" page does its own column picking
        self.cb_tr_scope.setEnabled(idx != 5)
        self.lst_tr_cols.setEnabled(idx != 5)

    def _on_tr_scope_changed(self, idx: int):
        self.lst_tr_cols.setVisible(idx == 1)

    def _refresh_all(self):
        """Re-fill diagnostics, dropdowns, preview after dataset change."""
        if self._df is None or self._df.empty:
            self.mdl_miss.setDataFrame(pd.DataFrame())
            self.mdl_neg.setDataFrame(pd.DataFrame())
            self.mdl_prev.setDataFrame(pd.DataFrame())
            self.mdl_hist.setDataFrame(pd.DataFrame())
            self.banner.hide()
            self.lbl_status.setText("No data loaded.")
            return
        self.mdl_miss.setDataFrame(missing_summary(self._df))
        self.mdl_neg.setDataFrame(negative_summary(self._df))
        self.mdl_prev.setDataFrame(self._df.head(200))
        self.mdl_hist.setDataFrame(self._pipeline.as_dataframe())

        # Refresh dropdowns
        all_cols = list(self._df.columns)
        num_cols = list(self._df.select_dtypes(include="number").columns)
        for cb in (self.imp_group_col, self.imp_dmu, self.imp_time):
            cur = cb.currentText(); cb.blockSignals(True); cb.clear()
            cb.addItems(all_cols); cb.setCurrentText(cur)
            cb.blockSignals(False)
        cur = self.imp_reg_target.currentText()
        self.imp_reg_target.blockSignals(True); self.imp_reg_target.clear()
        self.imp_reg_target.addItems(num_cols); self.imp_reg_target.setCurrentText(cur)
        self.imp_reg_target.blockSignals(False)
        cur = self.tr_expr_col.currentText()
        self.tr_expr_col.blockSignals(True); self.tr_expr_col.clear()
        self.tr_expr_col.addItems(all_cols); self.tr_expr_col.setCurrentText(cur)
        self.tr_expr_col.blockSignals(False)

        self.lst_neg_cols.clear(); self.lst_tr_cols.clear()
        for c in num_cols:
            self.lst_neg_cols.addItem(QListWidgetItem(c))
            self.lst_tr_cols.addItem(QListWidgetItem(c))

        # Banner
        n_miss = int(self._df.isna().sum().sum())
        n_neg = int((self._df.select_dtypes(include="number") < 0).sum().sum())
        if n_miss or n_neg:
            msg = []
            if n_miss:
                msg.append(f"<b>{n_miss}</b> missing cells")
            if n_neg:
                msg.append(f"<b>{n_neg}</b> negative cells")
            self.banner.setText(
                "Heads-up: " + " and ".join(msg) +
                ". Use the sub-tabs below to clean up, then click "
                "<b>'Use this dataset'</b>. Or click "
                "<i>'Skip (use original)'</i> to proceed without changes "
                "(only safe if you'll use RDM / modified SBM).")
            self.banner.show()
        else:
            self.banner.hide()

        n = len(self._df); m = len(self._df.columns)
        self.lbl_status.setText(f"{n} rows x {m} cols, "
                                  f"{len(self._pipeline)} step(s) applied")

    def _selected_cols(self, scope_combo, list_widget,
                        default_filter: Callable[[pd.DataFrame, str], bool] = None
                        ) -> Optional[List[str]]:
        idx = scope_combo.currentIndex()
        num = list(self._df.select_dtypes(include="number").columns)
        if idx == 0:
            return None  # all numeric
        if scope_combo.count() == 3 and idx == 1:
            # "Only ..." for negatives
            if default_filter:
                return [c for c in num if default_filter(self._df, c)]
            return num
        # custom selection (last index in either dialog)
        sel = [it.text() for it in list_widget.selectedItems()]
        return sel or None

    def _push_step(self, df_new, rep, label_in_status: str = ""):
        """Apply a step and refresh."""
        self._df = df_new
        self._pipeline.add(rep)
        self._refresh_all()
        if label_in_status:
            self.lbl_status.setText(label_in_status + "  |  "
                                      + self.lbl_status.text())

    # ---------- apply: imputation
    def _apply_imputation(self):
        if self._df is None: return
        m = self.cb_imp_method.currentData()
        kw = {}
        if m == "constant": kw["value"] = float(self.imp_const.value())
        elif m == "group_mean": kw["group_col"] = self.imp_group_col.currentText()
        elif m == "knn":
            kw["n_neighbors"] = int(self.imp_knn_k.value())
            kw["weights"] = self.imp_knn_w.currentText()
        elif m == "iterative": kw["max_iter"] = int(self.imp_iter.value())
        elif m == "regression":
            kw["target"] = self.imp_reg_target.currentText()
            kw["model"] = self.imp_reg_model.currentText()
        elif m in ("panel_ffill", "panel_bfill", "panel_linear"):
            kw["dmu_col"] = self.imp_dmu.currentText()
            kw["time_col"] = self.imp_time.currentText()
        elif m == "panel_mean":
            kw["dmu_col"] = self.imp_dmu.currentText()
        try:
            out, irep = impute_auto(self._df, m, **kw)
        except Exception as e:
            QMessageBox.critical(self, "Imputation failed", str(e)); return
        # Wrap in PreprocessReport for the unified history
        from ...preprocess.report import PreprocessReport
        rep = PreprocessReport(
            method=f"impute:{irep.method}",
            columns=irep.columns,
            params=irep.params,
            n_rows_before=len(self._df), n_rows_after=len(out),
            n_cols_before=len(self._df.columns), n_cols_after=len(out.columns),
            notes=f"{irep.n_imputed} cell(s) filled."
                  + (f" Dropped {irep.n_rows_dropped} row(s)."
                     if irep.n_rows_dropped else ""),
        )
        self._push_step(out, rep,
                         f"Applied imputation '{irep.method}' "
                         f"({irep.n_imputed} cells)")

    # ---------- apply: negative
    def _apply_negative(self):
        if self._df is None: return
        idx = self.cb_neg_method.currentIndex()
        cols = self._selected_cols(
            self.cb_neg_scope, self.lst_neg_cols,
            default_filter=lambda d, c: (d[c] < 0).any())
        try:
            if idx == 0:
                out, rep = translate_to_positive(self._df, columns=cols,
                    eps=float(self.neg_eps.value()),
                    only_if_negative=self.neg_only_if_neg.isChecked())
            elif idx == 1:
                out, rep = shift_by_constant(self._df,
                    value=float(self.neg_shift.value()), columns=cols)
            elif idx == 2:
                out, rep = absolute_values(self._df, columns=cols)
            elif idx == 3:
                out, rep = sign_split(self._df, columns=cols)
            elif idx == 4:
                out, rep = drop_negative_columns(self._df, columns=cols)
            elif idx == 5:
                out, rep = drop_negative_rows(self._df, columns=cols)
            else:
                return
        except Exception as e:
            QMessageBox.critical(self, "Negative-handling failed", str(e)); return
        self._push_step(out, rep, f"Applied {rep.method}")

    # ---------- apply: transform
    def _apply_transform(self):
        if self._df is None: return
        idx = self.cb_tr_method.currentIndex()
        if idx != 5:
            cols = self._selected_cols(self.cb_tr_scope, self.lst_tr_cols)
        try:
            if idx == 0:
                out, rep = transform_log(self._df, columns=cols,
                    base=self.tr_log_base.currentText(),
                    shift=float(self.tr_log_shift.value()))
            elif idx == 1:
                out, rep = transform_sqrt(self._df, columns=cols)
            elif idx == 2:
                out, rep = transform_standardize(self._df, columns=cols)
            elif idx == 3:
                out, rep = transform_normalize(self._df, columns=cols,
                    method=self.tr_norm_method.currentText(),
                    eps=float(self.tr_norm_eps.value()))
            elif idx == 4:
                out, rep = transform_winsorize(self._df, columns=cols,
                    lower=float(self.tr_win_lo.value()),
                    upper=float(self.tr_win_hi.value()))
            elif idx == 5:
                col = self.tr_expr_col.currentText()
                expr = self.tr_expr_text.text().strip()
                new = self.tr_expr_new.text().strip() or None
                if not col or not expr:
                    QMessageBox.information(self, "Transform",
                        "Pick a column and write an expression."); return
                out, rep = apply_expression(self._df, col, expr, new_column=new)
            else:
                return
        except Exception as e:
            QMessageBox.critical(self, "Transformation failed", str(e)); return
        self._push_step(out, rep, f"Applied {rep.method}")

    # ---------- history controls
    def _undo_last(self):
        if not self._pipeline.steps:
            return
        # Re-apply all steps except the last to a fresh copy
        self._pipeline.steps.pop()
        # Without storing intermediate frames, we can only "reset and replay"
        # using step params. Easier: reset and just drop the last step.
        # If user wants exact replay, they'd re-apply. For now, reset + warn.
        QMessageBox.information(self, "Undo",
            "Undo will reset to the original dataset and remove the last "
            "step from history. Re-apply the remaining steps if needed.")
        self._df = self._df_orig.copy() if self._df_orig is not None else None
        self._refresh_all()

    def _reset_all(self):
        if self._df_orig is None:
            return
        self._df = self._df_orig.copy()
        self._pipeline = PreprocessPipeline()
        self._refresh_all()

    def _on_skip(self):
        if self._df_orig is None:
            return
        self.data_committed.emit(self._df_orig.copy(), [])

    def _on_commit(self):
        if self._df is None:
            return
        steps = []
        for s in self._pipeline.steps:
            steps.append({"method": s.method, "columns": s.columns,
                          "params": s.params, "notes": s.notes})
        self.data_committed.emit(self._df.copy(), steps)
