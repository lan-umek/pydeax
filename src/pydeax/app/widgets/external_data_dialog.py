"""Unified dialog for fetching external data from public sources."""
from __future__ import annotations
from typing import Optional
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QComboBox, QLineEdit,
    QSpinBox, QPushButton, QDialogButtonBox, QLabel, QTableView, QHeaderView,
    QFrame, QMessageBox, QTextBrowser, QListWidget, QListWidgetItem,
    QGroupBox, QInputDialog, QTableWidget, QTableWidgetItem, QProgressDialog,
    QApplication,
)

from .results_table import DataFrameModel


SOURCES = {
    "Eurostat":   {"keys": ["dataset_code", "filters"],
                    "help": "EU statistics. Dataset code e.g. 'nama_10_gdp'. "
                            "Filters: 'geo=DE,FR,SI;time=2022'."},
    "OECD":       {"keys": ["dataset", "filter"],
                    "help": "OECD SDMX. Filter: e.g. 'DOCT_TOT.SVK+SVN+CZE.A.2020'."},
    "World Bank": {"keys": ["indicator", "countries", "year_from", "year_to"],
                    "help": "Indicator e.g. 'NY.GDP.PCAP.CD'. "
                            "Countries: ISO3 separated by ','."},
    "IMF":        {"keys": ["indicator", "countries", "year_from", "year_to"],
                    "help": "IMF Data Mapper indicator e.g. 'NGDPDPC' "
                            "(GDP/cap, USD). Countries ISO3."},
    "WHO":        {"keys": ["indicator", "countries", "year_from", "year_to"],
                    "help": "WHO GHO indicator e.g. 'WHOSIS_000001' (life "
                            "expectancy). Countries ISO3."},
    "ILO":        {"keys": ["dataflow", "filter"],
                    "help": "ILOSTAT dataflow e.g. 'EAP_DWAP_SEX_AGE_RT_A'. "
                            "Filter SDMX key, e.g. 'SVN..._T._T'."},
    "FAO":        {"keys": ["domain", "countries", "year_from", "year_to"],
                    "help": "FAOSTAT domain e.g. 'QCL'. Countries ISO3."},
    "SURS":       {"keys": ["table_path"],
                    "help": "SURS PxWeb table path. NOTE: most tables need "
                            "a query body; this dialog only fetches metadata."},
    "ECB":        {"keys": ["series_key", "start_period", "end_period"],
                    "help": "ECB SDW series e.g. 'EXR/M.USD.EUR.SP00.A'."},
}


# Mapping: source name -> name of the input field that holds the indicator code
CATALOG_CODE_FIELD = {
    "Eurostat":   "dataset_code",
    "OECD":       "dataset",
    "World Bank": "indicator",
    "IMF":        "indicator",
    "WHO":        "indicator",
    "ILO":        "dataflow",
    "FAO":        "domain",
    "SURS":       "table_path",
    "ECB":        "series_key",
}


class IndicatorCatalogDialog(QDialog):
    """Browse a curated indicator catalog and bulk-select with checkboxes."""

    def __init__(self, source_name: str, index_df: pd.DataFrame, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{source_name} - indicator catalog")
        self.resize(900, 600)
        self._source = source_name
        self._df = index_df.reset_index(drop=True)
        self._selected_codes: list[str] = []
        self._build()

    def selected_codes(self) -> list[str]:
        return list(self._selected_codes)

    def _build(self):
        layout = QVBoxLayout(self); layout.setSpacing(8)

        layout.addWidget(QLabel(
            f"<b>{self._source} indicator catalog</b> &mdash; "
            f"tick the indicators you want to fetch. "
            f"Each selected indicator will be fetched and added to the merge stack."))

        # Filter row
        flt_row = QHBoxLayout()
        flt_row.addWidget(QLabel("Filter:"))
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("type to filter by code or description...")
        self.ed_search.textChanged.connect(self._apply_filter)
        flt_row.addWidget(self.ed_search, 1)
        layout.addLayout(flt_row)

        # Table with checkbox column
        cols = list(self._df.columns)
        n_rows = len(self._df)
        self.tbl = QTableWidget(n_rows, len(cols) + 1)
        self.tbl.setHorizontalHeaderLabels([""] + cols)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl.setSelectionBehavior(QTableWidget.SelectRows)
        from PySide6.QtGui import QColor, QBrush
        SIGN_BG = {
            "signed":   QColor(255, 230, 230),  # light red - needs RDM/MSBM
            "nonneg":   QColor(255, 248, 220),  # light yellow
            "positive": QColor(225, 245, 225),  # light green - DEA-safe
        }
        SIGN_TIP = {
            "signed":   "Can be negative - use RDM or modified_sbm.",
            "nonneg":   "Non-negative (>= 0); zeros possible.",
            "positive": "Strictly positive in practice; safe for CCR/BCC/SBM.",
        }
        for i, (_, row) in enumerate(self._df.iterrows()):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable
                         | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Unchecked)
            self.tbl.setItem(i, 0, chk)
            sign_val = str(row.get("sign", "")) if "sign" in cols else ""
            bg = SIGN_BG.get(sign_val)
            tip = SIGN_TIP.get(sign_val, "")
            for j, c in enumerate(cols):
                it = QTableWidgetItem(str(row[c]))
                if bg is not None:
                    it.setBackground(QBrush(bg))
                if tip:
                    it.setToolTip(tip)
                self.tbl.setItem(i, j + 1, it)
            if bg is not None:
                chk.setBackground(QBrush(bg))
        hdr = self.tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        self.tbl.setColumnWidth(0, 36)
        for j in range(1, len(cols) + 1):
            hdr.setSectionResizeMode(j, QHeaderView.ResizeToContents)
        self.tbl.itemChanged.connect(self._update_count)
        # Allow toggling by clicking a row anywhere (convenience)
        self.tbl.cellClicked.connect(self._on_cell_clicked)
        layout.addWidget(self.tbl, 1)

        # Bulk-select / counter row
        sel_row = QHBoxLayout()
        btn_all = QPushButton("Select all visible")
        btn_all.setProperty("secondary", True)
        btn_all.clicked.connect(lambda: self._set_all(True))
        sel_row.addWidget(btn_all)
        btn_none = QPushButton("Clear selection")
        btn_none.setProperty("secondary", True)
        btn_none.clicked.connect(lambda: self._set_all(False))
        sel_row.addWidget(btn_none)
        self.btn_validate = QPushButton("Validate codes")
        self.btn_validate.setProperty("secondary", True)
        self.btn_validate.setToolTip(
            "Test each code against the live API to find broken / renamed "
            "ones. By default only validates ticked rows; if none are "
            "ticked, validates all visible rows. Takes a few seconds per "
            "code.")
        self.btn_validate.clicked.connect(self._validate_codes)
        sel_row.addWidget(self.btn_validate)
        sel_row.addStretch(1)
        self.lbl_count = QLabel("0 selected")
        sel_row.addWidget(self.lbl_count)
        layout.addLayout(sel_row)

        # OK / Cancel
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Fetch all selected")
        bb.accepted.connect(self._on_accept)
        bb.rejected.connect(self.reject)
        layout.addWidget(bb)

    def _apply_filter(self, text: str):
        text = text.strip().lower()
        for i in range(self.tbl.rowCount()):
            if not text:
                self.tbl.setRowHidden(i, False); continue
            visible = False
            for j in range(1, self.tbl.columnCount()):
                it = self.tbl.item(i, j)
                if it and text in it.text().lower():
                    visible = True; break
            self.tbl.setRowHidden(i, not visible)

    def _set_all(self, state: bool):
        flag = Qt.Checked if state else Qt.Unchecked
        self.tbl.blockSignals(True)
        for i in range(self.tbl.rowCount()):
            if not self.tbl.isRowHidden(i):
                self.tbl.item(i, 0).setCheckState(flag)
        self.tbl.blockSignals(False)
        self._update_count()

    def _on_cell_clicked(self, row: int, col: int):
        if col == 0:
            return  # native checkbox handles it
        chk = self.tbl.item(row, 0)
        if chk is None: return
        chk.setCheckState(Qt.Unchecked if chk.checkState() == Qt.Checked
                           else Qt.Checked)

    def _update_count(self, *args):
        n = sum(1 for i in range(self.tbl.rowCount())
                if self.tbl.item(i, 0) is not None
                and self.tbl.item(i, 0).checkState() == Qt.Checked)
        self.lbl_count.setText(f"{n} selected")

    def _validate_codes(self):
        """Run live-API validation on selected (or all visible) codes."""
        # Collect target rows (their code + their row index in the table)
        # Locate the 'code' column (1 by default since first data column)
        code_col = 1
        for j in range(1, self.tbl.columnCount()):
            h = self.tbl.horizontalHeaderItem(j)
            if h and h.text().strip().lower() == "code":
                code_col = j; break

        targets = []  # list of (row_idx, code)
        for i in range(self.tbl.rowCount()):
            chk = self.tbl.item(i, 0)
            cv = self.tbl.item(i, code_col)
            if chk is None or cv is None:
                continue
            if chk.checkState() == Qt.Checked:
                targets.append((i, cv.text()))

        if not targets:
            # Fallback: validate all currently visible rows
            for i in range(self.tbl.rowCount()):
                if self.tbl.isRowHidden(i):
                    continue
                cv = self.tbl.item(i, code_col)
                if cv is not None:
                    targets.append((i, cv.text()))

        if not targets:
            QMessageBox.information(self, "Validate codes",
                "No codes to validate."); return

        ret = QMessageBox.question(
            self, "Validate codes",
            f"Will run a minimal live-API fetch for <b>{len(targets)}</b> "
            f"code(s) from <b>{self._source}</b>. This typically takes "
            f"1-5 seconds per code (network-dependent). Continue?",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
        if ret != QMessageBox.Yes:
            return

        from PySide6.QtGui import QColor, QBrush
        from ...sources._validation import validate_codes

        STATUS_BG = {
            "ok":         QColor(225, 245, 225),  # green
            "empty":      QColor(255, 248, 220),  # yellow
            "too-large":  QColor(225, 245, 245),  # cyan-ish
            "404":        QColor(255, 220, 220),  # red
            "timeout":    QColor(255, 235, 200),  # orange
            "error":      QColor(255, 220, 220),  # red
        }

        pg = QProgressDialog(
            f"Validating {len(targets)} code(s) from {self._source}...",
            "Cancel", 0, len(targets), self)
        pg.setWindowModality(Qt.WindowModal)
        pg.setMinimumDuration(0)

        # Map from code -> row_idx for fast back-fill
        code_to_row = {c: i for i, c in targets}
        codes_only = [c for _, c in targets]
        # Counters for summary
        counts = {"ok": 0, "empty": 0, "too-large": 0,
                  "404": 0, "timeout": 0, "error": 0}

        cancelled = {"v": False}
        def _cb(i, total, current_code):
            if pg.wasCanceled():
                cancelled["v"] = True
                return False
            pg.setValue(i)
            if current_code:
                pg.setLabelText(f"Validating {current_code}  "
                                f"({i + 1}/{total})")
            QApplication.processEvents()
            return True

        try:
            res_df = validate_codes(self._source, codes_only,
                                      progress_callback=_cb)
        except Exception as e:
            QMessageBox.critical(self, "Validate codes",
                f"Validation failed: {e}"); return
        finally:
            pg.setValue(len(targets))

        # Update row colors and counters
        for _, r in res_df.iterrows():
            code = r["code"]; status = r["status"]; note = r["notes"]
            counts[status] = counts.get(status, 0) + 1
            row_idx = code_to_row.get(code)
            if row_idx is None:
                continue
            bg = STATUS_BG.get(status)
            for j in range(self.tbl.columnCount()):
                it = self.tbl.item(row_idx, j)
                if it is None:
                    continue
                if bg is not None:
                    it.setBackground(QBrush(bg))
                it.setToolTip(f"{status}: {note}")

        # Summary
        n_total = sum(counts.values())
        n_ok = counts.get("ok", 0)
        n_bad = counts.get("404", 0) + counts.get("error", 0)
        n_other = n_total - n_ok - n_bad
        title = "Validation done"
        if cancelled["v"]:
            title += " (cancelled)"
        QMessageBox.information(
            self, title,
            f"<b>Validated {n_total} code(s).</b><br>"
            f"&#9989; ok: <b>{n_ok}</b><br>"
            f"&#10060; not found / error: <b>{n_bad}</b><br>"
            f"other (empty / timeout / too-large): <b>{n_other}</b><br><br>"
            f"Rows are colour-coded; hover over a row for details.")

    def _on_accept(self):
        # Find the "code" column (index function always provides one); fall back
        # to column 1 (first data column) if header is named otherwise.
        code_col = 1
        for j in range(1, self.tbl.columnCount()):
            h = self.tbl.horizontalHeaderItem(j)
            if h and h.text().strip().lower() == "code":
                code_col = j; break
        codes: list[str] = []
        for i in range(self.tbl.rowCount()):
            it = self.tbl.item(i, 0)
            if it and it.checkState() == Qt.Checked:
                cv = self.tbl.item(i, code_col)
                if cv:
                    codes.append(cv.text())
        if not codes:
            QMessageBox.information(self, "Catalog",
                                      "Tick at least one indicator first.")
            return
        self._selected_codes = codes
        self.accept()


class ExternalDataDialog(QDialog):
    """Pick a public-data source, set parameters, preview, accept."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("External data")
        self.resize(960, 760)
        self._df: Optional[pd.DataFrame] = None
        self._stack = []   # list of (label, source_name, fetched_df)
        self._build()

    def df(self) -> Optional[pd.DataFrame]:
        return self._df

    def source_label(self) -> str:
        return self.cb_source.currentText()

    # ---------------------------------------------------------- UI
    def _build(self):
        outer = QVBoxLayout(self); outer.setSpacing(10)

        # Source row
        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("Source:"))
        self.cb_source = QComboBox()
        self.cb_source.addItems(list(SOURCES.keys()))
        self.cb_source.currentTextChanged.connect(self._on_source_changed)
        src_row.addWidget(self.cb_source); src_row.addStretch(1)
        outer.addLayout(src_row)

        # Help text
        self.lbl_help = QLabel(""); self.lbl_help.setWordWrap(True)
        self.lbl_help.setProperty("role", "hint")
        outer.addWidget(self.lbl_help)

        # Parameters card
        self.params_card = QFrame(); self.params_card.setProperty("card", True)
        self.params_form = QFormLayout(self.params_card)
        self.params_form.setContentsMargins(14, 14, 14, 14); self.params_form.setSpacing(8)
        outer.addWidget(self.params_card)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_browse = QPushButton("Browse indicators...")
        self.btn_browse.setProperty("secondary", True)
        self.btn_browse.clicked.connect(self._browse_indicators)
        btn_row.addWidget(self.btn_browse)
        self.btn_catalog = QPushButton("Catalog (pick many)...")
        self.btn_catalog.setToolTip(
            "Open a catalog of curated indicators with checkboxes. "
            "Select several at once and they'll be fetched and added "
            "to the merge stack automatically.")
        self.btn_catalog.clicked.connect(self._open_catalog)
        btn_row.addWidget(self.btn_catalog)
        self.btn_fetch = QPushButton("Fetch data")
        self.btn_fetch.clicked.connect(self._do_fetch)
        btn_row.addWidget(self.btn_fetch)
        btn_row.addStretch(1)
        outer.addLayout(btn_row)

        # Status
        self.lbl_status = QLabel(""); self.lbl_status.setProperty("role", "subtitle")
        outer.addWidget(self.lbl_status)

        # Preview table
        prev = QFrame(); prev.setProperty("card", True)
        pl = QVBoxLayout(prev); pl.setContentsMargins(8, 8, 8, 8)
        pl.addWidget(QLabel("<b>Preview</b>"))
        self.tbl = QTableView(); self.tbl.setSortingEnabled(True)
        self.mdl = DataFrameModel(); self.tbl.setModel(self.mdl)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        pl.addWidget(self.tbl, 1)
        outer.addWidget(prev, 1)

        # Browser for indicator index (hidden by default)
        self.txt_idx = QTextBrowser(); self.txt_idx.setMaximumHeight(180)
        self.txt_idx.hide()
        outer.addWidget(self.txt_idx)

        # ---- Merge stack ----
        stack_box = QGroupBox("Merge stack (build a multi-indicator dataset)")
        sl = QVBoxLayout(stack_box); sl.setContentsMargins(12, 16, 12, 10)
        hint = QLabel(
            "After Fetch, click <b>Add to merge stack</b> to remember this "
            "indicator. Repeat for more indicators (e.g. GDP + population + R&amp;D). "
            "Then click <b>Merge stack and use</b> to combine them into a wide "
            "DEA-ready table.")
        hint.setProperty("role", "hint"); hint.setWordWrap(True)
        sl.addWidget(hint)
        self.lst_stack = QListWidget()
        self.lst_stack.setMaximumHeight(110)
        sl.addWidget(self.lst_stack)
        srow = QHBoxLayout()
        self.btn_add_stack = QPushButton("Add to merge stack")
        self.btn_add_stack.clicked.connect(self._add_to_stack)
        srow.addWidget(self.btn_add_stack)
        self.btn_remove_stack = QPushButton("Remove selected")
        self.btn_remove_stack.setProperty("secondary", True)
        self.btn_remove_stack.clicked.connect(self._remove_from_stack)
        srow.addWidget(self.btn_remove_stack)
        self.btn_clear_stack = QPushButton("Clear stack")
        self.btn_clear_stack.setProperty("secondary", True)
        self.btn_clear_stack.clicked.connect(self._clear_stack)
        srow.addWidget(self.btn_clear_stack)
        srow.addStretch(1)
        self.btn_merge = QPushButton("Merge stack and use")
        self.btn_merge.clicked.connect(self._merge_and_accept)
        srow.addWidget(self.btn_merge)
        sl.addLayout(srow)
        outer.addWidget(stack_box)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Use single fetch")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        outer.addWidget(bb)

        self._on_source_changed(self.cb_source.currentText())

    # ---------------------------------------------------------- merge stack
    def _label_for_current(self) -> str:
        name = self.cb_source.currentText()
        # Try to find an indicator-like value
        for k in ("indicator", "dataset_code", "dataflow", "domain",
                   "series_key", "table_path", "dataset"):
            if k in self._inputs:
                v = self._inputs[k].text() if hasattr(self._inputs[k], "text") else None
                if v:
                    return f"{name}: {v}"
        return name

    def _add_to_stack(self):
        if self._df is None or self._df.empty:
            QMessageBox.information(self, "Merge stack",
                                      "Fetch some data first.")
            return
        label = self._label_for_current()
        self._stack.append((label, self.cb_source.currentText(), self._df.copy()))
        self.lst_stack.addItem(QListWidgetItem(f"{label}  ({len(self._df)} rows)"))
        self.lbl_status.setText(f"Stack: {len(self._stack)} item(s)")

    def _remove_from_stack(self):
        for it in list(self.lst_stack.selectedItems()):
            row = self.lst_stack.row(it)
            self.lst_stack.takeItem(row)
            del self._stack[row]
        self.lbl_status.setText(f"Stack: {len(self._stack)} item(s)")

    def _clear_stack(self):
        self._stack.clear()
        self.lst_stack.clear()
        self.lbl_status.setText("Stack: empty")

    def _merge_and_accept(self):
        """Pivot each fetched long-format DF to wide and merge on DMU (+ Time)."""
        if not self._stack:
            QMessageBox.information(self, "Merge stack",
                                      "Add at least two items to the stack.")
            return
        try:
            merged = self._merge_stack()
        except Exception as e:
            QMessageBox.critical(self, "Merge failed", str(e)); return
        self._df = merged
        self.mdl.setDataFrame(merged.head(500))
        self.lbl_status.setText(f"Merged - {len(merged)} rows, {len(merged.columns)} cols")
        # Accept the dialog so the caller picks up the merged df
        self.accept()

    def _merge_stack(self) -> pd.DataFrame:
        """Heuristic pivot+join: each fetched DF should have a DMU-like column
        (country, country_code, area, geo, ref_area), an indicator-like column
        and a value column."""
        DMU_CANDIDATES   = ["country_code", "country", "geo", "ref_area",
                            "area", "AREA", "REF_AREA", "GEO"]
        TIME_CANDIDATES  = ["year", "time", "Time", "TIME_PERIOD", "TIME", "PERIOD"]
        IND_CANDIDATES   = ["indicator", "INDICATOR", "MEASURE", "indicator_code",
                            "code"]
        VAL_CANDIDATES   = ["value", "VALUE", "OBS_VALUE", "Value"]

        def _find(cols, candidates):
            for c in candidates:
                if c in cols: return c
            return None

        wide_pieces = []
        for label, src, df in self._stack:
            cols = list(df.columns)
            dmu = _find(cols, DMU_CANDIDATES)
            tm  = _find(cols, TIME_CANDIDATES)
            ind = _find(cols, IND_CANDIDATES)
            val = _find(cols, VAL_CANDIDATES)
            if dmu is None or val is None:
                # If we can't find the conventional columns, just keep df.
                wide_pieces.append(df.copy())
                continue
            keep = [c for c in (dmu, tm, ind, val) if c]
            d = df[keep].copy()
            # If indicator column is missing, derive from label
            if ind is None:
                d["__indicator__"] = label.split(": ", 1)[-1]
                ind = "__indicator__"
            # Pivot to wide
            idx = [dmu] + ([tm] if tm else [])
            piv = d.pivot_table(index=idx, columns=ind, values=val,
                                  aggfunc="mean").reset_index()
            piv.columns = [str(c) for c in piv.columns]
            wide_pieces.append(piv)

        if not wide_pieces:
            return pd.DataFrame()

        # Outer-join all pieces on common id columns
        merged = wide_pieces[0]
        for p in wide_pieces[1:]:
            on = [c for c in merged.columns if c in p.columns and
                   c.lower() in [k.lower() for k in
                                  ["country_code","country","geo","ref_area","area",
                                   "year","time","time_period"]]]
            if on:
                merged = pd.merge(merged, p, on=on, how="outer")
            else:
                merged = pd.concat([merged, p], axis=1)
        return merged

    def _on_source_changed(self, name: str):
        # Clear and rebuild form
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self._inputs = {}
        cfg = SOURCES.get(name, {})
        self.lbl_help.setText(cfg.get("help", ""))
        for k in cfg.get("keys", []):
            if k.startswith("year"):
                w = QSpinBox(); w.setRange(1900, 2100); w.setValue(2022)
            else:
                w = QLineEdit()
            self.params_form.addRow(k.replace("_", " ").title() + ":", w)
            self._inputs[k] = w

    def _val(self, key, default=None):
        w = self._inputs.get(key)
        if w is None: return default
        if hasattr(w, "value"):
            return w.value()
        return w.text().strip() or default

    # ---------------------------------------------------------- actions
    def _browse_indicators(self):
        name = self.cb_source.currentText()
        from ...sources import (eurostat_table_index, oecd_dataset_index,
                                  worldbank_indicator_index, imf_indicator_index,
                                  who_indicator_index, ilo_indicator_index,
                                  fao_domain_index, surs_table_index,
                                  ecb_series_index)
        getters = {
            "Eurostat":   eurostat_table_index,
            "OECD":       oecd_dataset_index,
            "World Bank": worldbank_indicator_index,
            "IMF":        imf_indicator_index,
            "WHO":        who_indicator_index,
            "ILO":        ilo_indicator_index,
            "FAO":        fao_domain_index,
            "SURS":       surs_table_index,
            "ECB":        ecb_series_index,
        }
        if name not in getters:
            self.txt_idx.setHtml(f"<i>No curated index for {name}.</i>")
            self.txt_idx.show(); return
        df = getters[name]()
        html = "<table border='1' cellpadding='4' style='font-size:9pt;'>"
        html += "<tr>" + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr>"
        for _, r in df.iterrows():
            html += "<tr>" + "".join(f"<td>{v}</td>" for v in r.values) + "</tr>"
        html += "</table>"
        self.txt_idx.setHtml(html)
        self.txt_idx.show()

    def _fetch_current(self) -> pd.DataFrame:
        """Run a fetch using the current input values; raise on failure.

        Pure logic only - no UI side effects, so it can be called from
        bulk-fetch routines as well as the single-fetch button.
        """
        name = self.cb_source.currentText()
        from ...sources import (fetch_eurostat, fetch_oecd, fetch_worldbank,
                                  fetch_imf, fetch_who, fetch_ilo,
                                  fetch_fao, fetch_surs, fetch_ecb)
        if name == "Eurostat":
            code = self._val("dataset_code")
            flt_raw = self._val("filters", "")
            filters = None
            if flt_raw:
                filters = {}
                for kv in flt_raw.split(";"):
                    if "=" not in kv: continue
                    k, v = kv.split("=", 1)
                    filters[k.strip()] = (v.strip().split(",")
                                           if "," in v else v.strip())
            return fetch_eurostat(code, filters=filters)
        if name == "OECD":
            return fetch_oecd(self._val("dataset"), self._val("filter", "all"))
        if name == "World Bank":
            return fetch_worldbank(self._val("indicator"),
                                     self._val("countries", "").split(","),
                                     year_from=self._val("year_from"),
                                     year_to=self._val("year_to"))
        if name == "IMF":
            return fetch_imf(self._val("indicator"),
                               self._val("countries", "").split(","),
                               year_from=self._val("year_from"),
                               year_to=self._val("year_to"))
        if name == "WHO":
            return fetch_who(self._val("indicator"),
                               country=self._val("countries", "").split(","),
                               year_from=self._val("year_from"),
                               year_to=self._val("year_to"))
        if name == "ILO":
            return fetch_ilo(self._val("dataflow"),
                               key=self._val("filter", "all"))
        if name == "FAO":
            return fetch_fao(self._val("domain"),
                               self._val("countries", "").split(","),
                               year_from=self._val("year_from"),
                               year_to=self._val("year_to"))
        if name == "SURS":
            return fetch_surs(self._val("table_path"))
        if name == "ECB":
            return fetch_ecb(self._val("series_key"),
                               start_period=self._val("start_period"),
                               end_period=self._val("end_period"))
        return pd.DataFrame()

    def _do_fetch(self):
        name = self.cb_source.currentText()
        self.lbl_status.setText(f"Fetching from {name}...")
        try:
            df = self._fetch_current()
        except Exception as e:
            QMessageBox.critical(self, f"{name} fetch failed", str(e))
            self.lbl_status.setText(f"Failed: {e}")
            return
        self._df = df
        self.mdl.setDataFrame(df.head(500))
        self.lbl_status.setText(f"OK - {len(df)} rows fetched")

    # ---------------------------------------------------------- bulk catalog
    def _open_catalog(self):
        name = self.cb_source.currentText()
        from ...sources import (eurostat_table_index, oecd_dataset_index,
                                  worldbank_indicator_index, imf_indicator_index,
                                  who_indicator_index, ilo_indicator_index,
                                  fao_domain_index, surs_table_index,
                                  ecb_series_index)
        getters = {
            "Eurostat":   eurostat_table_index,
            "OECD":       oecd_dataset_index,
            "World Bank": worldbank_indicator_index,
            "IMF":        imf_indicator_index,
            "WHO":        who_indicator_index,
            "ILO":        ilo_indicator_index,
            "FAO":        fao_domain_index,
            "SURS":       surs_table_index,
            "ECB":        ecb_series_index,
        }
        if name not in getters:
            QMessageBox.information(self, "Catalog",
                f"There is no curated indicator catalog for {name} yet.")
            return

        # Smart-default: bulk-fetching Eurostat with no filters can hit
        # the API's 413 "Request Entity Too Large" limit, or return huge
        # responses (>500k rows). Offer a sensible default before continuing.
        if name == "Eurostat" and "filters" in self._inputs:
            cur_flt = self._inputs["filters"].text().strip()
            if not cur_flt:
                ret = QMessageBox.question(
                    self, "Eurostat: no filters set",
                    "You are about to bulk-fetch Eurostat data with no "
                    "filters.<br><br>"
                    "Some tables will fail with HTTP 413 (Request Entity Too "
                    "Large), and successful ones may return hundreds of "
                    "thousands of rows.<br><br>"
                    "Use sensible defaults? <i>(EU27 countries, year 2022)</i>",
                    QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                    QMessageBox.Yes)
                if ret == QMessageBox.Cancel:
                    return
                if ret == QMessageBox.Yes:
                    EU27 = ("AT,BE,BG,CY,CZ,DE,DK,EE,EL,ES,FI,FR,HR,HU,IE,"
                            "IT,LT,LU,LV,MT,NL,PL,PT,RO,SE,SI,SK")
                    self._inputs["filters"].setText(f"geo={EU27};time=2022")

        # Same idea for World Bank and IMF (they accept countries + year range)
        if name in ("World Bank", "IMF") and "countries" in self._inputs:
            cur_c = self._inputs["countries"].text().strip()
            if not cur_c:
                ret = QMessageBox.question(
                    self, f"{name}: no countries set",
                    f"Bulk-fetching {name} without country filters will "
                    f"return data for every country in the database "
                    f"(~250 entries). Use a sensible default? "
                    f"<i>(EU27 ISO3 codes)</i>",
                    QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                    QMessageBox.Yes)
                if ret == QMessageBox.Cancel:
                    return
                if ret == QMessageBox.Yes:
                    EU27_ISO3 = ("AUT,BEL,BGR,CYP,CZE,DEU,DNK,EST,GRC,ESP,"
                                  "FIN,FRA,HRV,HUN,IRL,ITA,LTU,LUX,LVA,MLT,"
                                  "NLD,POL,PRT,ROU,SWE,SVN,SVK")
                    self._inputs["countries"].setText(EU27_ISO3)
        try:
            cat_df = getters[name]()
        except Exception as e:
            QMessageBox.critical(self, "Catalog",
                                   f"Failed to load catalog: {e}")
            return
        if cat_df is None or cat_df.empty:
            QMessageBox.information(self, "Catalog",
                                      f"Catalog for {name} is empty.")
            return

        field = CATALOG_CODE_FIELD.get(name)
        if not field or field not in self._inputs:
            QMessageBox.warning(self, "Catalog",
                f"Cannot bulk-fetch from {name}: no indicator field is exposed.")
            return

        dlg = IndicatorCatalogDialog(name, cat_df, self)
        if not dlg.exec():
            return
        codes = dlg.selected_codes()
        if not codes:
            return
        self._bulk_fetch_codes(name, field, codes)

    def _bulk_fetch_codes(self, name: str, field: str, codes: list):
        """Iterate over codes, fetch each one, push to merge stack."""
        pg = QProgressDialog(
            f"Fetching {len(codes)} indicators from {name}...",
            "Cancel", 0, len(codes), self)
        pg.setWindowModality(Qt.WindowModal)
        pg.setMinimumDuration(0)
        ok_n = 0
        failed = []
        for i, code in enumerate(codes):
            if pg.wasCanceled():
                break
            pg.setValue(i)
            pg.setLabelText(f"Fetching {code}  ({i + 1}/{len(codes)})")
            QApplication.processEvents()
            self._inputs[field].setText(str(code))
            try:
                df = self._fetch_current()
            except Exception as e:
                msg = str(e)
                if "413" in msg or "Request Entity Too Large" in msg:
                    msg = ("HTTP 413 - response too large. Add filters "
                           "(e.g. fewer countries / years) and retry.")
                elif "404" in msg or "Not Found" in msg:
                    msg = ("HTTP 404 - dataset code not found. The code may "
                           "have been renamed or removed; check the source's "
                           "current dataset list.")
                elif "416" in msg:
                    msg = "HTTP 416 - filter values out of range."
                elif "timed out" in msg.lower() or "timeout" in msg.lower():
                    msg = "Timeout - the source server is slow; retry later."
                failed.append(f"{code}: {msg}")
                continue
            if df is None or df.empty:
                failed.append(f"{code}: no rows")
                continue
            self._df = df
            self.mdl.setDataFrame(df.head(500))
            label = f"{name}: {code}"
            self._stack.append((label, name, df.copy()))
            self.lst_stack.addItem(QListWidgetItem(
                f"{label}  ({len(df)} rows)"))
            ok_n += 1
        pg.setValue(len(codes))
        self.lbl_status.setText(
            f"Catalog: {ok_n}/{len(codes)} fetched, "
            f"stack size = {len(self._stack)}")

        if failed:
            preview = "\n".join(failed[:12])
            more = (f"\n(+{len(failed) - 12} more)"
                    if len(failed) > 12 else "")
            QMessageBox.warning(self, "Catalog fetch - some failures",
                f"Added {ok_n} of {len(codes)} indicators to the merge stack.\n\n"
                f"Failed:\n{preview}{more}")
        else:
            QMessageBox.information(self, "Catalog fetch",
                f"All {ok_n} indicators added to the merge stack.\n\n"
                f"Tip: review the stack below, then click "
                f"'Merge stack and use' to build a wide DEA-ready table.")
