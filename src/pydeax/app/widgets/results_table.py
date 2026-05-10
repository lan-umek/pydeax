"""
Rich results table with sorting, live filtering, and conditional formatting.
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd

from PySide6.QtCore import (Qt, QAbstractTableModel, QModelIndex, QSortFilterProxyModel,
                            Signal)
from PySide6.QtGui import QColor, QBrush, QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QComboBox, QPushButton,
    QTableView, QHeaderView, QLabel, QCheckBox, QFrame, QFileDialog
)


# -------------------------------------------------------------------- model
class DataFrameModel(QAbstractTableModel):
    """Pandas DataFrame model with optional cell-level conditional formatting.

    Conditional formatting rules
    ----------------------------
    * If a column name starts with ``efficiency`` (or equals ``"eff"``), each
      cell is coloured along a green-yellow-red gradient based on the value
      relative to the column min/max.
    * If a column starts with ``slack_``, cells are coloured by the magnitude
      relative to the column max (red-tinted; 0 = white).
    * Other numeric columns get a soft blue gradient (helps spot outliers).
    """

    def __init__(self, df: pd.DataFrame = None, conditional: bool = True):
        super().__init__()
        self._df = df if df is not None else pd.DataFrame()
        self._conditional = conditional
        self._stats = self._compute_stats()

    # ----- API
    def setDataFrame(self, df: pd.DataFrame):
        self.beginResetModel()
        self._df = df
        self._stats = self._compute_stats()
        self.endResetModel()

    def dataFrame(self) -> pd.DataFrame:
        return self._df

    def setConditional(self, on: bool):
        self._conditional = bool(on)
        # re-emit colouring
        if not self._df.empty:
            self.dataChanged.emit(self.index(0, 0),
                                  self.index(self.rowCount() - 1,
                                             self.columnCount() - 1),
                                  [Qt.BackgroundRole])

    # ----- internals
    def _compute_stats(self):
        stats = {}
        for c in self._df.columns:
            if self._df[c].dtype.kind in "iufc":
                col = self._df[c].astype(float)
                stats[c] = (np.nanmin(col), np.nanmax(col), col)
        return stats

    # ----- Qt overrides
    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df.index)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        col = self._df.columns[index.column()]
        v = self._df.iat[index.row(), index.column()]
        if role == Qt.DisplayRole or role == Qt.EditRole:
            if isinstance(v, float):
                if np.isnan(v): return ""
                return f"{v:.4f}"
            return str(v)
        if role == Qt.TextAlignmentRole:
            return Qt.AlignRight | Qt.AlignVCenter \
                   if isinstance(v, (int, float, np.floating)) \
                   else Qt.AlignLeft | Qt.AlignVCenter
        if role == Qt.BackgroundRole and self._conditional and col in self._stats:
            lo, hi, _ = self._stats[col]
            if hi == lo or not np.isfinite(v):
                return None
            t = (float(v) - lo) / (hi - lo)
            if col.lower().startswith("efficiency") or col.lower() == "eff":
                # 1.0 = green, 0.0 = red
                return QBrush(QColor.fromHsvF(t / 3.0, 0.45, 1.0))
            if col.lower().startswith("slack"):
                # 0 white, max red
                return QBrush(QColor.fromHsvF(0.02, 0.10 + 0.5 * t, 1.0))
            # generic numeric -> soft blue
            return QBrush(QColor.fromHsvF(0.55, 0.06 + 0.20 * t, 1.0))
        if role == Qt.FontRole and col.lower().startswith("efficiency"):
            f = QFont()
            f.setBold(True)
            return f
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            if orientation == Qt.Horizontal:
                return str(self._df.columns[section])
            return str(self._df.index[section])
        if role == Qt.FontRole:
            f = QFont(); f.setBold(True); return f
        return None

    def sort(self, column, order=Qt.AscendingOrder):
        col = self._df.columns[column]
        self.layoutAboutToBeChanged.emit()
        self._df = self._df.sort_values(by=col,
                                         ascending=(order == Qt.AscendingOrder),
                                         na_position="last", kind="mergesort")
        self.layoutChanged.emit()


# -------------------------------------------------------------------- proxy
class _MultiColumnFilterProxy(QSortFilterProxyModel):
    """Filter that matches the substring against every column."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._filter = ""

    def setFilterText(self, text: str):
        self._filter = text.lower()
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row, source_parent):
        if not self._filter:
            return True
        m = self.sourceModel()
        for c in range(m.columnCount()):
            v = m.data(m.index(source_row, c, source_parent), Qt.DisplayRole)
            if v is not None and self._filter in str(v).lower():
                return True
        # also match index
        idx = m.headerData(source_row, Qt.Vertical, Qt.DisplayRole)
        if idx is not None and self._filter in str(idx).lower():
            return True
        return False


# -------------------------------------------------------------------- view
class ResultsTable(QWidget):
    """Rich table widget with sort + filter + conditional formatting."""

    exportRequested = Signal(str)  # emits chosen file path

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # toolbar
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Filter:"))
        self.ed_filter = QLineEdit()
        self.ed_filter.setPlaceholderText("type to filter rows…")
        self.ed_filter.textChanged.connect(self._on_filter)
        bar.addWidget(self.ed_filter, 1)

        self.cb_cond = QCheckBox("Conditional formatting")
        self.cb_cond.setChecked(True)
        self.cb_cond.toggled.connect(self._on_cond_toggle)
        bar.addWidget(self.cb_cond)

        self.btn_csv = QPushButton("Export CSV")
        self.btn_csv.setProperty("secondary", True)
        self.btn_csv.clicked.connect(lambda: self._export("csv"))
        bar.addWidget(self.btn_csv)
        self.btn_xlsx = QPushButton("Export Excel")
        self.btn_xlsx.setProperty("secondary", True)
        self.btn_xlsx.clicked.connect(lambda: self._export("xlsx"))
        bar.addWidget(self.btn_xlsx)
        lay.addLayout(bar)

        # table
        self._model = DataFrameModel(pd.DataFrame())
        self._proxy = _MultiColumnFilterProxy(self)
        self._proxy.setSourceModel(self._model)
        self.table = QTableView()
        self.table.setModel(self._proxy)
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setDefaultSectionSize(24)
        lay.addWidget(self.table, 1)

        # status
        self.lbl_status = QLabel("0 rows"); self.lbl_status.setProperty("role", "hint")
        lay.addWidget(self.lbl_status)

    def setDataFrame(self, df: pd.DataFrame):
        self._model.setDataFrame(df)
        self.table.resizeColumnsToContents()
        self._update_status()

    def dataFrame(self) -> pd.DataFrame:
        return self._model.dataFrame()

    def _on_filter(self, text):
        self._proxy.setFilterText(text)
        self._update_status()

    def _on_cond_toggle(self, on: bool):
        self._model.setConditional(on)

    def _update_status(self):
        total = self._model.rowCount()
        shown = self._proxy.rowCount()
        self.lbl_status.setText(f"{shown} of {total} rows shown")

    def _export(self, kind: str):
        if self._model.dataFrame().empty:
            return
        if kind == "csv":
            path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "results.csv",
                                                  "CSV (*.csv)")
            if path:
                self._model.dataFrame().to_csv(path, index_label="DMU")
                self.exportRequested.emit(path)
        elif kind == "xlsx":
            path, _ = QFileDialog.getSaveFileName(self, "Save Excel", "results.xlsx",
                                                  "Excel (*.xlsx)")
            if path:
                try:
                    self._model.dataFrame().to_excel(path)
                    self.exportRequested.emit(path)
                except ImportError as e:
                    from PySide6.QtWidgets import QMessageBox
                    QMessageBox.warning(
                        self, "Excel export not available",
                        "The 'openpyxl' package is required for .xlsx export.\n\n"
                        "Install it via the terminal with:\n"
                        "    python -m pip install openpyxl\n\n"
                        f"(Original error: {e})")
                except Exception as e:
                    from PySide6.QtWidgets import QMessageBox
                    QMessageBox.critical(self, "Export failed", str(e))
