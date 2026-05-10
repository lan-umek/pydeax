"""
pydeax-app - modern PySide6 desktop application.

Tabs:
    1. Data       - load CSV / Excel / built-in / Eurostat / OECD / WB
    2. Roles      - drag-and-drop variables to role boxes
    3. Model      - pick a DEA model and options
    4. Results    - sortable + filterable table with conditional formatting,
                    plus customisable charts with PNG/PDF/SVG/JPG export.
    5. Statistics - correlations, group tests, OLS/Tobit/Logit, sensitivity.

Run:
    pydeax-app
or
    python -m pydeax.app.main
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QAction, QFont
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QFileDialog, QComboBox, QLabel, QTabWidget,
        QFormLayout, QSpinBox, QDoubleSpinBox, QMessageBox, QFrame,
        QHeaderView, QGroupBox, QTextEdit, QInputDialog, QSizePolicy,
    )
except ImportError as e:
    raise SystemExit(
        "PySide6 is not installed. Install the GUI extra with:\n"
        '    pip install -e ".[all,dev]"\n'
        f"(import error: {e})"
    ) from e

from .. import (ccr, bcc, nirs, ndrs, fdh, additive, sbm, ddf,
                super_efficiency, cross_efficiency, two_stage_relational,
                three_stage, fuzzy_alpha_cut, simar_wilson_bootstrap,
                malmquist, window_analysis, dynamic_dea,
                # A series additions
                rdm, modified_sbm,
                order_m, order_alpha,
                csw_aggregate, csw_max_min,
                super_sbm, game_cross_efficiency,
                hicks_moorsteen, fare_primont, dynamic_sbm)
from ..datasets import (load_charnes1978, load_charnes1981, load_banker1984,
                        load_sherman_gold_1985, load_hospitals, load_banks,
                        load_universities, load_airlines, load_insurance,
                        load_electricity, load_farms, load_countries_eu,
                        load_panel_hospitals, list_datasets)
from .._model_meta import MODEL_META, get_model_info
from ..datasets._meta import DATASET_META, get_dataset_info
from .style import STYLESHEET, STYLESHEET_DARK, ACCENT, get_stylesheet
from .widgets.roles_panel import RolesPanel
from .widgets.results_table import ResultsTable
from .widgets.plot_panel import PlotPanel, PALETTES
from .widgets.stats_panel import StatsPanel
from .widgets.report_tab import ReportTab


# =========================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("pydeax - Data Envelopment Analysis")
        self.resize(1320, 860)
        self._df: Optional[pd.DataFrame] = None
        self._result = None
        self._build()
        self._build_menu()
        self.statusBar().showMessage("Ready - load data to begin")

    # ------------------------------------------------------------------ UI
    def _build(self):
        header = QFrame(); header.setProperty("card", True)
        h_lay = QHBoxLayout(header); h_lay.setContentsMargins(20, 14, 20, 14)
        title = QLabel("pydeax"); title.setProperty("role", "title")
        sub = QLabel("Data Envelopment Analysis toolkit")
        sub.setProperty("role", "subtitle")
        col = QVBoxLayout(); col.setSpacing(0); col.addWidget(title); col.addWidget(sub)
        h_lay.addLayout(col); h_lay.addStretch(1)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_data_tab(),    "1. Data")
        from .widgets.preprocess_tab import PreprocessTab
        self.preprocess_tab = PreprocessTab()
        self.preprocess_tab.data_committed.connect(self._on_preprocess_committed)
        self.tabs.addTab(self.preprocess_tab,       "2. Preprocess")
        self.tabs.addTab(self._build_roles_tab(),   "3. Roles")
        self.tabs.addTab(self._build_model_tab(),   "4. Model")
        self.tabs.addTab(self._build_results_tab(), "5. Results")
        self.stats_panel = StatsPanel()
        self.tabs.addTab(self.stats_panel,          "6. Statistics")
        from .widgets.ai_outputs_tab import AIOutputsTab
        self.ai_outputs_tab = AIOutputsTab()
        self.tabs.addTab(self.ai_outputs_tab,       "7. AI outputs")
        self.report_tab = ReportTab()
        # Wire the report tab so it can pull ticked AI entries:
        self.report_tab.set_ai_provider(
            lambda: self.ai_outputs_tab.get_included_entries())
        self.tabs.addTab(self.report_tab,           "8. Report")

        wrap = QWidget(); wlay = QVBoxLayout(wrap)
        wlay.setContentsMargins(12, 12, 12, 12); wlay.setSpacing(10)
        wlay.addWidget(header, 0)
        wlay.addWidget(self.tabs, 1)
        self.setAcceptDrops(True)
        self.setCentralWidget(wrap)

    # ------------------------------------------------------------------ Data
    def _build_data_tab(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setSpacing(10)
        card = QFrame(); card.setProperty("card", True)
        c_lay = QHBoxLayout(card); c_lay.setContentsMargins(14, 12, 14, 12); c_lay.setSpacing(10)

        btn_open = QPushButton("Open CSV / Excel...")
        btn_open.clicked.connect(self._open_file)
        c_lay.addWidget(btn_open)

        c_lay.addWidget(QLabel("Built-in:"))
        self.cb_dataset = QComboBox()
        self.cb_dataset.setMinimumWidth(170)
        self.cb_dataset.addItem("(none)")
        for name in list_datasets():
            self.cb_dataset.addItem(name)
        self.cb_dataset.currentTextChanged.connect(self._load_builtin)
        c_lay.addWidget(self.cb_dataset)

        btn_ext = QPushButton("External data...")
        btn_ext.setProperty("secondary", True)
        btn_ext.setToolTip("Eurostat, OECD, World Bank, IMF, WHO, ILO, FAO, SURS, ECB")
        btn_ext.clicked.connect(self._open_external_data_dialog)
        c_lay.addWidget(btn_ext)
        btn_imp = QPushButton("Missing values...")
        btn_imp.setProperty("secondary", True)
        btn_imp.setToolTip("Inspect and impute missing values (mean/median/KNN/MICE/panel ffill...)")
        btn_imp.clicked.connect(self._open_imputation_dialog)
        c_lay.addWidget(btn_imp)
        c_lay.addStretch(1)
        lay.addWidget(card)

        # Dataset info card (filled when a built-in dataset is selected)
        self.info_card = QFrame(); self.info_card.setProperty("card", True)
        ic = QVBoxLayout(self.info_card); ic.setContentsMargins(14, 12, 14, 12)
        ic_ttl = QLabel("Dataset info"); ic_ttl.setProperty("role", "card-title")
        ic.addWidget(ic_ttl)
        self.lbl_info = QLabel(
            "Select a built-in dataset above to see its description and reference.")
        self.lbl_info.setWordWrap(True); self.lbl_info.setTextFormat(Qt.RichText)
        ic.addWidget(self.lbl_info)
        lay.addWidget(self.info_card)

        preview_card = QFrame(); preview_card.setProperty("card", True)
        p_lay = QVBoxLayout(preview_card); p_lay.setContentsMargins(12, 12, 12, 12)
        ttl = QLabel("Data preview"); ttl.setProperty("role", "card-title")
        p_lay.addWidget(ttl)
        self.preview = ResultsTable()
        self.preview.btn_csv.hide(); self.preview.btn_xlsx.hide(); self.preview.cb_cond.hide()
        p_lay.addWidget(self.preview, 1)
        lay.addWidget(preview_card, 1)
        return w

    # ------------------------------------------------------------------ Roles
    def _build_roles_tab(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setSpacing(10)
        info = QFrame(); info.setProperty("card", True)
        info_lay = QVBoxLayout(info); info_lay.setContentsMargins(14, 12, 14, 12)
        ttl = QLabel("Assign variable roles"); ttl.setProperty("role", "card-title")
        info_lay.addWidget(ttl)
        hint = QLabel(
            "Use the [+] / [-] buttons in each role box, drag &amp; drop, or "
            "right-click a variable for the <i>Move to...</i> menu.")
        hint.setProperty("role", "hint"); hint.setWordWrap(True)
        info_lay.addWidget(hint)
        lay.addWidget(info)
        self.roles = RolesPanel()
        # Refresh which models are selectable whenever roles change.
        # Connection set up here once; the slot itself tolerates being
        # called before cb_model exists (during initial build).
        self.roles.changed.connect(self._refresh_model_availability)
        lay.addWidget(self.roles, 1)
        return w

    # ------------------------------------------------------------------
    # Disable models that don't fit the current variable roles.
    # ------------------------------------------------------------------
    # Maps each model code to the set of roles it REQUIRES. If a required
    # role is not present in the current dataset, the model gets greyed
    # out in the dropdown. Codes match the strings used to populate
    # `self.cb_model` in `_build_model_tab`.
    _MODEL_ROLE_REQUIREMENTS = {
        # Panel / time-indexed models -- need a "Time" column
        "Malmquist (panel)":          {"Time"},
        "Hicks-Moorsteen (panel)":    {"Time"},
        "Fare-Primont TFP (panel)":   {"Time"},
        "Window analysis (panel)":    {"Time"},
        "Dynamic DEA (panel)":        {"Time", "Intermediates"},
        "Dynamic SBM (panel)":        {"Time", "Intermediates"},
        # Network / two-stage -- need intermediates
        "Two-stage (Kao-Hwang)":      {"Intermediates"},
        "Three-stage (Fried)":        {"Intermediates"},
    }

    def _refresh_model_availability(self):
        """Disable model dropdown entries whose role requirements aren't met.

        Called whenever the user moves columns between roles. Models that
        cannot run on the current data are greyed out (visible but not
        selectable) and a tooltip explains why.
        """
        if not hasattr(self, "cb_model"):
            return  # called before the Model tab was built
        try:
            current_roles = self.roles.roles()  # {column: role}
        except Exception:
            return
        present = set(current_roles.values())

        model = self.cb_model.model()
        # Remember the currently selected code so we can restore (or
        # silently switch to CCR) if the user's pick gets disabled.
        cur_code = self.cb_model.currentData()
        cur_index = self.cb_model.currentIndex()

        # Visual styling: enabled = strong dark text, disabled = washed-out
        # grey + italic + leading "[needs ...]" prefix so users can also
        # spot the difference at a glance from the closed combobox.
        from PySide6.QtGui import QFont as _QFont, QBrush as _QBrush, QColor as _QColor
        enabled_font  = _QFont(); enabled_font.setItalic(False); enabled_font.setBold(False)
        disabled_font = _QFont(); disabled_font.setItalic(True); disabled_font.setBold(False)
        enabled_color  = _QBrush(_QColor("#1f2328"))   # near-black, full contrast
        disabled_color = _QBrush(_QColor("#9CA3AF"))   # muted grey

        for i in range(self.cb_model.count()):
            item = model.item(i)
            if item is None:
                continue
            code = self.cb_model.itemData(i)
            need = self._MODEL_ROLE_REQUIREMENTS.get(code, set())
            missing = need - present
            # Get the original label text (strip any prior "[needs ...] " prefix
            # that we may have prepended on a previous refresh).
            raw_label = item.text()
            # Strip any prior icon+prefix we may have prepended on an
            # earlier refresh. Tries the icon variants first, then plain.
            for prefix_marker in ("🚫  [needs", "[needs", "✓ "):
                if raw_label.startswith(prefix_marker):
                    if prefix_marker.endswith("[needs"):
                        end = raw_label.find("] ")
                        if end > 0:
                            raw_label = raw_label[end + 2:]
                    else:
                        raw_label = raw_label[len(prefix_marker):]
                    break
            if missing:
                # Disable but keep visible. The 🚫 icon makes disabled
                # rows obvious even at a glance, and the "[needs ...]"
                # prefix tells the user exactly which role is missing.
                prefix = f"🚫  [needs {', '.join(sorted(missing))}] "
                item.setText(prefix + raw_label)
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled
                                & ~Qt.ItemIsSelectable)
                item.setForeground(disabled_color)
                item.setFont(disabled_font)
                item.setToolTip(
                    f"{code} requires: {', '.join(sorted(need))}.\n"
                    f"Missing: {', '.join(sorted(missing))}.\n"
                    f"Move a column to that role on the Roles tab to enable.")
            else:
                item.setText(raw_label)
                item.setFlags(item.flags() | Qt.ItemIsEnabled
                                | Qt.ItemIsSelectable)
                item.setForeground(enabled_color)
                item.setFont(enabled_font)
                item.setToolTip("")

        # If the user's previously selected model just became disabled,
        # silently fall back to CCR (always valid).
        if cur_code and cur_code in self._MODEL_ROLE_REQUIREMENTS:
            cur_item = model.item(cur_index)
            if cur_item is not None and not (cur_item.flags() & Qt.ItemIsEnabled):
                for j in range(self.cb_model.count()):
                    if self.cb_model.itemData(j) == "CCR (CRS)":
                        self.cb_model.setCurrentIndex(j)
                        break

    # ------------------------------------------------------------------ Model
    def _build_model_tab(self):
        w = QWidget(); lay = QHBoxLayout(w); lay.setSpacing(10)
        controls = QFrame(); controls.setProperty("card", True); controls.setMinimumWidth(360)
        cf = QFormLayout(controls); cf.setContentsMargins(14, 14, 14, 14); cf.setSpacing(10)
        ttl = QLabel("Model & options"); ttl.setProperty("role", "card-title")
        cf.addRow(ttl)

        self.cb_model = QComboBox()
        # We keep the short code as the actual data, and show "code -- long name"
        model_codes = ["CCR (CRS)", "BCC (VRS)", "NIRS", "NDRS", "FDH",
                       "Additive", "SBM (CRS)", "SBM (VRS)", "DDF",
                       "Super-efficiency CRS", "Super-SBM",
                       "Cross-efficiency", "Game cross-efficiency",
                       "CSW (aggregate)", "CSW (maxmin)",
                       "Order-m (robust)", "Order-alpha (robust)",
                       "RDM (negative data)", "Modified SBM (negative data)",
                       "Two-stage (Kao-Hwang)", "Three-stage (Fried)",
                       "Fuzzy alpha-cut", "Simar-Wilson bootstrap",
                       "Malmquist (panel)", "Hicks-Moorsteen (panel)",
                       "Fare-Primont TFP (panel)",
                       "Window analysis (panel)",
                       "Dynamic DEA (panel)", "Dynamic SBM (panel)"]
        for code in model_codes:
            info = get_model_info(code)
            ln = info.get("long_name", "")
            if ln and ln != code:
                label = code + "  --  " + ln
            else:
                label = code
            self.cb_model.addItem(label, userData=code)
        cf.addRow("Model:", self.cb_model)
        self.cb_orient = QComboBox()
        self.cb_orient.addItems(["input", "output", "non-oriented"])
        cf.addRow("Orientation:", self.cb_orient)
        self.sb_alpha = QDoubleSpinBox(); self.sb_alpha.setRange(0, 1)
        self.sb_alpha.setSingleStep(0.05); self.sb_alpha.setValue(0.5)
        cf.addRow("Fuzzy alpha:", self.sb_alpha)
        self.sb_b = QSpinBox(); self.sb_b.setRange(50, 5000); self.sb_b.setValue(300)
        cf.addRow("Bootstrap B:", self.sb_b)
        self.btn_run = QPushButton(">  Run analysis")
        self.btn_run.clicked.connect(self._run_model)
        cf.addRow(self.btn_run)
        self.txt_log = QTextEdit(); self.txt_log.setReadOnly(True); self.txt_log.setMaximumHeight(180)
        cf.addRow("Log:", self.txt_log)
        lay.addWidget(controls, 0)

        right = QFrame(); right.setProperty("card", True)
        rl = QVBoxLayout(right); rl.setContentsMargins(14, 14, 14, 14); rl.setSpacing(8)
        rttl = QLabel("Model description"); rttl.setProperty("role", "card-title")
        rl.addWidget(rttl)
        self.lbl_desc = QLabel(""); self.lbl_desc.setWordWrap(True); self.lbl_desc.setMinimumWidth(500)
        rl.addWidget(self.lbl_desc, 1)
        lay.addWidget(right, 1)
        self.cb_model.currentTextChanged.connect(
            lambda _t: self._update_model_description(self._current_model_code()))
        self._update_model_description(self._current_model_code())
        # Initial pass: disable models whose required roles aren't yet met.
        self._refresh_model_availability()
        return w


    def _current_model_code(self) -> str:
        """Return the short code (userData) of the selected model."""
        d = self.cb_model.currentData()
        if d:
            return d
        # fallback: split on " -- "
        return self.cb_model.currentText().split("  --  ")[0]

    def _update_model_description(self, name: str):
        info = get_model_info(name)
        long_name = info.get("long_name", name)
        year = info.get("year")
        ref = info.get("reference", "")
        what = info.get("what", "")
        when_use = info.get("when_use", "")
        when_avoid = info.get("when_avoid", "")
        needs = info.get("needs", "")
        h3_style = f"color:{ACCENT};margin:0 0 4px 0;"
        ref_style = "color:#5B6776;font-size:9pt;margin:0 0 10px 0;"
        html = []
        year_str = f" ({year})" if year else ""
        html.append(f'<h3 style="{h3_style}">{long_name}{year_str}</h3>')
        if ref:
            html.append(f'<p style="{ref_style}"><i>{ref}</i></p>')
        if what:
            html.append(f'<p><b>What it does</b><br>{what}</p>')
        if when_use:
            html.append(f'<p style="color:#2E933C;"><b>+ Use when:</b> {when_use}</p>')
        if when_avoid:
            html.append(f'<p style="color:#C44536;"><b>- Avoid when:</b> {when_avoid}</p>')
        if needs:
            html.append(f'<p><b>Required data:</b> {needs}</p>')
        self.lbl_desc.setTextFormat(Qt.RichText)
        self.lbl_desc.setText("".join(html))

    # ------------------------------------------------------------------ Results
    def _build_results_tab(self):
        w = QWidget(); lay = QVBoxLayout(w); lay.setSpacing(10)
        self.kpi_row = QFrame(); self.kpi_row.setProperty("card", True)
        kr = QHBoxLayout(self.kpi_row); kr.setContentsMargins(14, 10, 14, 10); kr.setSpacing(20)
        self.kpi_n         = self._make_kpi("DMUs", "-")
        self.kpi_mean      = self._make_kpi("Mean efficiency", "-")
        self.kpi_efficient = self._make_kpi("# efficient", "-")
        self.kpi_min       = self._make_kpi("Min", "-")
        self.kpi_model     = self._make_kpi("Model", "-")
        for k in (self.kpi_n, self.kpi_mean, self.kpi_efficient, self.kpi_min, self.kpi_model):
            kr.addWidget(k)
        kr.addStretch(1)
        lay.addWidget(self.kpi_row)

        sub = QTabWidget()
        self.tbl_results = ResultsTable()
        sub.addTab(self.tbl_results, "Scores")

        self.plot_bar = PlotPanel(plot_id="efficiency_bar",
                                  default_title="Efficiency scores",
                                  default_xlabel="Efficiency", default_ylabel="DMU",
                                  replot_callback=self._cb_bar)
        self.plot_bar._opts["color"]  = "#C44536"
        self.plot_bar._opts["color2"] = "#2E933C"
        self.plot_bar._set_swatch(self.plot_bar.lbl_color,  "#C44536")
        self.plot_bar._set_swatch(self.plot_bar.lbl_color2, "#2E933C")
        sub.addTab(self.plot_bar, "Bar chart")

        self.plot_hist = PlotPanel(plot_id="efficiency_hist",
                                   default_title="Distribution of efficiency",
                                   default_xlabel="Efficiency", default_ylabel="Count",
                                   replot_callback=self._cb_hist)
        self.plot_hist._opts["color"]  = "#1A6E8E"
        self.plot_hist._opts["color2"] = "#E0A458"
        self.plot_hist._set_swatch(self.plot_hist.lbl_color,  "#1A6E8E")
        self.plot_hist._set_swatch(self.plot_hist.lbl_color2, "#E0A458")
        sub.addTab(self.plot_hist, "Distribution")

        self.plot_frontier = PlotPanel(plot_id="frontier",
                                       default_title="Frontier",
                                       replot_callback=self._cb_frontier)
        self.plot_frontier._opts["color"]  = "#C44536"
        self.plot_frontier._opts["color2"] = "#2E933C"
        self.plot_frontier._set_swatch(self.plot_frontier.lbl_color,  "#C44536")
        self.plot_frontier._set_swatch(self.plot_frontier.lbl_color2, "#2E933C")
        sub.addTab(self.plot_frontier, "Frontier")

        self.plot_ref = PlotPanel(plot_id="reference_set",
                                  default_title="Reference set (lambda matrix)",
                                  replot_callback=self._cb_refset)
        self.plot_ref._opts["color"] = "#0E4D64"
        sub.addTab(self.plot_ref, "Reference set")

        self.plot_slacks = PlotPanel(plot_id="slacks",
                                     default_title="",
                                     replot_callback=self._cb_slacks)
        self.plot_slacks._opts["color"]  = "#C44536"
        self.plot_slacks._opts["color2"] = "#1A6E8E"
        self.plot_slacks._set_swatch(self.plot_slacks.lbl_color,  "#C44536")
        self.plot_slacks._set_swatch(self.plot_slacks.lbl_color2, "#1A6E8E")
        sub.addTab(self.plot_slacks, "Slacks")

        lay.addWidget(sub, 1)
        return w

    def _make_kpi(self, label: str, value: str) -> QFrame:
        f = QFrame(); f.setStyleSheet("QFrame{border:none;}")
        lay = QVBoxLayout(f); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        lab = QLabel(label); lab.setStyleSheet("color:#5B6776;font-size:9pt;")
        val = QLabel(value); val.setStyleSheet(f"color:{ACCENT};font-size:18pt;font-weight:700;")
        lay.addWidget(val); lay.addWidget(lab)
        f._value_label = val
        return f

    def _set_kpi(self, frame, value):
        frame._value_label.setText(str(value))

    # ------------------------------------------------------------------ menu
    def _build_menu(self):
        m_file = self.menuBar().addMenu("&File")
        a_open = QAction("Open file...", self); a_open.setShortcut("Ctrl+O")
        a_open.triggered.connect(self._open_file); m_file.addAction(a_open)
        # Recent files submenu (rebuilt every time it opens)
        self.menu_recent = m_file.addMenu("Open recent")
        self.menu_recent.aboutToShow.connect(self._refresh_recent_menu)
        m_file.addSeparator()
        a_save_proj = QAction("Save project...", self)
        a_save_proj.setShortcut("Ctrl+S")
        a_save_proj.triggered.connect(self._save_project)
        m_file.addAction(a_save_proj)
        a_open_proj = QAction("Open project...", self)
        a_open_proj.setShortcut("Ctrl+Shift+O")
        a_open_proj.triggered.connect(self._open_project)
        m_file.addAction(a_open_proj)
        a_templ = QAction("Industry templates...", self)
        a_templ.setShortcut("Ctrl+T")
        a_templ.triggered.connect(self._open_templates_dialog)
        m_file.addAction(a_templ)
        m_file.addSeparator()
        a_ai = QAction("AI settings...", self)
        a_ai.triggered.connect(self._open_ai_settings)
        m_file.addAction(a_ai)
        a_describe = QAction("AI describe current result...", self)
        a_describe.setShortcut("Ctrl+D")
        a_describe.triggered.connect(self._ai_describe_result)
        m_file.addAction(a_describe)
        a_ai_data = QAction("AI describe loaded dataset...", self)
        a_ai_data.triggered.connect(self._ai_describe_dataset)
        m_file.addAction(a_ai_data)
        a_ai_sug = QAction("AI suggest model...", self)
        a_ai_sug.triggered.connect(self._ai_suggest_model)
        m_file.addAction(a_ai_sug)
        a_ai_peer = QAction("AI explain selected DMU...", self)
        a_ai_peer.triggered.connect(self._ai_explain_peer)
        m_file.addAction(a_ai_peer)
        a_ai_yaml = QAction("AI generate experiment YAML...", self)
        a_ai_yaml.triggered.connect(self._ai_generate_yaml)
        m_file.addAction(a_ai_yaml)
        m_file.addSeparator()
        a_quit = QAction("Quit", self); a_quit.setShortcut("Ctrl+Q")
        a_quit.triggered.connect(self.close); m_file.addAction(a_quit)
        # ---- Advanced models menu
        m_adv = self.menuBar().addMenu("&Advanced")
        a_adv = QAction("Advanced DEA models...", self)
        a_adv.setShortcut("Ctrl+Shift+A")
        a_adv.triggered.connect(self._open_advanced_models)
        m_adv.addAction(a_adv)
        m_adv.addSeparator()
        a_save_yaml = QAction("Save current setup as experiment YAML...", self)
        a_save_yaml.triggered.connect(self._save_experiment_yaml)
        m_adv.addAction(a_save_yaml)
        a_load_yaml = QAction("Run experiment YAML...", self)
        a_load_yaml.triggered.connect(self._run_experiment_yaml)
        m_adv.addAction(a_load_yaml)

        # ---- View menu (dark mode + appearance customisation)
        from PySide6.QtCore import QSettings
        from PySide6.QtGui import QActionGroup
        from .style import (PALETTES, AVAILABLE_FONTS, AVAILABLE_FONT_SIZES,
                            DEFAULT_PALETTE, DEFAULT_FONT_FAMILY, DEFAULT_FONT_SIZE)
        self._qsettings = QSettings("pydeax", "app")

        m_view = self.menuBar().addMenu("&View")
        self.act_dark = QAction("Dark mode", self, checkable=True)
        self.act_dark.setShortcut("Ctrl+Shift+D")
        is_dark = bool(self._qsettings.value("ui/dark", False, type=bool))
        self.act_dark.setChecked(is_dark)
        self.act_dark.toggled.connect(self._toggle_dark_mode)
        m_view.addAction(self.act_dark)
        m_view.addSeparator()

        # ---- Appearance submenu --------------------------------------
        m_app = m_view.addMenu("Appearance")

        # Color theme (palette) — radio group
        m_palette = m_app.addMenu("Accent colour")
        self._palette_group = QActionGroup(self); self._palette_group.setExclusive(True)
        cur_pal = str(self._qsettings.value("ui/palette", DEFAULT_PALETTE, type=str))
        if cur_pal not in PALETTES:
            cur_pal = DEFAULT_PALETTE
        for name in PALETTES.keys():
            a = QAction(name, self, checkable=True)
            a.setChecked(name == cur_pal)
            a.triggered.connect(lambda _checked, n=name: self._set_palette(n))
            self._palette_group.addAction(a)
            m_palette.addAction(a)
        m_palette.addSeparator()
        a_pick_color = QAction("Custom colour...", self)
        a_pick_color.triggered.connect(self._pick_custom_accent)
        m_palette.addAction(a_pick_color)

        # Font family
        m_font = m_app.addMenu("Font family")
        self._font_group = QActionGroup(self); self._font_group.setExclusive(True)
        cur_font = str(self._qsettings.value("ui/font_family", DEFAULT_FONT_FAMILY, type=str))
        for name in AVAILABLE_FONTS:
            a = QAction(name, self, checkable=True)
            a.setChecked(name == cur_font)
            a.triggered.connect(lambda _checked, n=name: self._set_font_family(n))
            self._font_group.addAction(a)
            m_font.addAction(a)
        m_font.addSeparator()
        a_font_dialog = QAction("Choose font from system...", self)
        a_font_dialog.triggered.connect(self._pick_font_dialog)
        m_font.addAction(a_font_dialog)

        # Font size
        m_size = m_app.addMenu("Font size")
        self._size_group = QActionGroup(self); self._size_group.setExclusive(True)
        cur_size = int(self._qsettings.value("ui/font_size", DEFAULT_FONT_SIZE, type=int))
        for sz in AVAILABLE_FONT_SIZES:
            a = QAction(f"{sz} pt", self, checkable=True)
            a.setChecked(sz == cur_size)
            a.triggered.connect(lambda _checked, s=sz: self._set_font_size(s))
            self._size_group.addAction(a)
            m_size.addAction(a)

        m_app.addSeparator()
        a_reset = QAction("Reset to defaults", self)
        a_reset.triggered.connect(self._reset_appearance)
        m_app.addAction(a_reset)

        m_help = self.menuBar().addMenu("&Help")
        a_about = QAction("About pydeax", self)
        a_about.triggered.connect(lambda: QMessageBox.about(
            self, "About",
            "<b>pydeax</b> - DEA toolkit<br>Version 0.1.0<br>MIT licence<br><br>(c) 2026 Lan Umek"))
        m_help.addAction(a_about)

    # ==================================================================
    # Slots - data loading
    # ==================================================================

    def _open_advanced_models(self):
        """Open the Advanced DEA models dialog."""
        from .widgets.advanced_dialog import AdvancedModelsDialog
        if self._df is None or self._df.empty:
            QMessageBox.information(self, "Advanced models",
                "Load a dataset first."); return
        roles = self.roles.roles()
        inp = [c for c, r in roles.items() if r in ("Inputs", "Input")]
        out = [c for c, r in roles.items() if r in ("Outputs", "Output")]
        if not inp or not out:
            QMessageBox.information(self, "Advanced models",
                "Mark at least one Input and one Output column in the Roles tab."); return
        dlg = AdvancedModelsDialog(self._df, self.roles.dmu_column() or "DMU",
                                      inp, out, self)
        dlg.exec()

    def _save_experiment_yaml(self):
        """Export the current data + roles + model selection to a YAML
        experiment file that can be re-run with `python -m pydeax run`."""
        from PySide6.QtWidgets import QFileDialog
        if self._df is None or self._df.empty:
            QMessageBox.information(self, "Save experiment YAML",
                "Load a dataset first."); return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save experiment YAML", "experiment.yaml",
            "YAML files (*.yaml *.yml)")
        if not path:
            return
        try:
            import yaml
        except ImportError:
            QMessageBox.critical(self, "Save experiment YAML",
                "PyYAML not installed. Install with: pip install pyyaml")
            return
        roles = self.roles.roles()
        inp = [c for c, r in roles.items() if r in ("Inputs", "Input")]
        out = [c for c, r in roles.items() if r in ("Outputs", "Output")]
        dmu = self.roles.dmu_column() or "DMU"
        # Save data to sibling CSV
        from pathlib import Path
        data_csv = Path(path).with_suffix(".csv")
        self._df.to_csv(data_csv, index=False)
        # Build spec
        model_code = self._current_model_code()
        # Map common GUI codes -> Experiment registry names
        code_map = {"CCR (CRS)": "ccr", "BCC (VRS)": "bcc",
                    "NIRS": "nirs", "NDRS": "ndrs", "FDH": "fdh",
                    "Additive": "additive", "DDF": "ddf",
                    "SBM (CRS)": "sbm", "SBM (VRS)": "sbm",
                    "Super-efficiency CRS": "super_efficiency",
                    "Super-SBM": "super_sbm",
                    "Cross-efficiency": "cross_efficiency",
                    "CSW (aggregate)": "csw_aggregate",
                    "CSW (maxmin)": "csw_max_min",
                    "Order-m (robust)": "order_m",
                    "Order-alpha (robust)": "order_alpha",
                    "RDM (negative data)": "rdm",
                    "Modified SBM (negative data)": "modified_sbm",
                    "Hicks-Moorsteen (panel)": "hicks_moorsteen",
                    "Fare-Primont TFP (panel)": "fare_primont"}
        model_name = code_map.get(model_code, model_code.lower().replace(" ", "_"))
        model_kw = {"name": model_name,
                    "orientation": self.cb_orient.currentText()}
        if "SBM (VRS)" in model_code:
            model_kw["rts"] = "vrs"
        elif "SBM" in model_code or model_code in ("CCR (CRS)",):
            model_kw["rts"] = "crs"
        spec = {
            "name": f"{Path(path).stem} (saved from GUI)",
            "description": f"Auto-exported from pydeax GUI on Lan's machine.",
            "data": {"source": "csv", "path": str(data_csv)},
            "roles": {"dmu": dmu, "inputs": inp, "outputs": out},
            "model": model_kw,
            "output": {"path": f"{Path(path).stem}_results.csv", "format": "csv"},
        }
        with open(path, "w") as f:
            yaml.safe_dump(spec, f, sort_keys=False)
        QMessageBox.information(self, "Saved",
            f"Experiment YAML saved to:\n{path}\n\n"
            f"Sibling data CSV:\n{data_csv}\n\n"
            f"Re-run later with:\n  python -m pydeax run \"{path}\"")

    def _run_experiment_yaml(self):
        """Load an experiment YAML, run it, and display the results."""
        from PySide6.QtWidgets import QFileDialog
        from ..experiment import Experiment
        path, _ = QFileDialog.getOpenFileName(
            self, "Run experiment YAML", "",
            "YAML files (*.yaml *.yml);;JSON files (*.json)")
        if not path:
            return
        try:
            if path.lower().endswith(".json"):
                exp = Experiment.from_json(path)
            else:
                exp = Experiment.from_yaml(path)
            res = exp.run()
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            QMessageBox.critical(self, "Run experiment YAML failed",
                f"<b>{type(e).__name__}: {e}</b><br><br>"
                f"<pre>{tb[-1500:]}</pre>")
            return
        def _fmt(v, default="n/a"):
            try:
                return f"{float(v):.4f}"
            except (TypeError, ValueError):
                return str(v) if v is not None else default
        msg = (f"<b>{exp.name}</b><br><br>"
                f"n_dmus: {res.summary.get('n_dmus')}<br>"
                f"model: {res.summary.get('model')}<br>"
                f"mean efficiency: {_fmt(res.summary.get('mean_efficiency'))}<br>"
                f"min efficiency: {_fmt(res.summary.get('min_efficiency'))}<br>"
                f"n efficient: {res.summary.get('n_efficient', 'n/a')}<br><br>"
                f"data hash:   {res.data_hash[:16]}...<br>"
                f"config hash: {res.config_hash[:16]}...")
        QMessageBox.information(self, "Experiment run", msg)

    def _open_ai_settings(self):
        from .widgets.ai_dialog import AISettingsDialog, save_settings
        dlg = AISettingsDialog(self)
        if dlg.exec():
            save_settings(dlg.values())
            self.statusBar().showMessage("AI settings saved.")

    def _ai_describe_result(self):
        if self._result is None:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "AI describe", "Run a model first.")
            return
        from .widgets.ai_dialog import load_settings, AIDescribeDialog
        from ..ai import describe_result, DEFAULT_PROMPTS, chat_complete
        settings = load_settings()
        if not settings.api_key:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "AI describe",
                                  "No API key set. Open File -> AI Settings to configure.")
            return
        # Build the default executive-summary prompt
        from .._result import MalmquistResult as _MR
        if isinstance(self._result, _MR):
            res_descr = (f"Malmquist productivity panel result with "
                         f"{self._result.mi.shape[0]} DMUs over "
                         f"{self._result.mi.shape[1]} period transitions.")
            default_prompt = (
                "Interpret this DEA Malmquist productivity panel.\n"
                f"{res_descr}\n\n"
                "Mean MI per DMU is the average productivity change. Provide a "
                "6-9 sentence executive summary covering: who grew, who fell, "
                "what drove it (efficiency change vs technical change), and "
                "any policy / management implications.")
        else:
            import numpy as np
            eff = np.asarray(self._result.efficiency, float)
            eff_clean = eff[~np.isnan(eff)]
            names = self._result.dmu_names or [f"DMU{i+1}" for i in range(len(eff))]
            order = np.argsort(eff)
            top = ", ".join([f"{names[i]} ({eff[i]:.3f})" for i in order[-5:][::-1]])
            bot = ", ".join([f"{names[i]} ({eff[i]:.3f})" for i in order[:5]])
            default_prompt = DEFAULT_PROMPTS["result"].format(
                model=self._result.model, n=len(eff),
                mean_eff=eff_clean.mean(),
                n_eff=int(((np.abs(eff - 1) < 1e-6)).sum()),
                top=top, bot=bot,
                context=f"Dataset: {self.cb_dataset.currentText()}")
        def runner(prompt):
            reply = chat_complete(prompt, settings=settings)
            # Log every Run-click into AI outputs tab so the user can
            # later pick which one to include in the final report.
            self._log_ai("Executive summary", reply,
                            source="describe_result", prompt=prompt)
            return reply
        dlg = AIDescribeDialog(default_prompt, runner, parent=self,
                                 title="AI executive summary")
        dlg.exec()


    # ---------- AI advisors (cat-1 extensions)
    def _log_ai(self, title: str, response: str, *,
                  source: str = "", prompt: str = ""):
        """Persist an AI-generated text into the AI outputs tab."""
        if hasattr(self, "ai_outputs_tab"):
            try:
                self.ai_outputs_tab.add_entry(
                    title, response, prompt=prompt, source=source)
            except Exception:
                pass

    def _ai_describe_dataset(self):
        """Biblium-style summary of the currently-loaded dataset."""
        if self._df is None or self._df.empty:
            QMessageBox.information(self, "AI describe dataset",
                "Load a dataset first."); return
        from .widgets.ai_dialog import load_settings
        from ..ai import describe_dataset
        settings = load_settings()
        try:
            txt = describe_dataset(self._df, settings=settings)
        except Exception as e:
            QMessageBox.critical(self, "AI describe dataset failed", str(e))
            return
        self._log_ai("Dataset summary", txt, source="describe_dataset")
        from .widgets.ai_dialog import AIResultDialog
        AIResultDialog(text=txt, title="AI - dataset summary",
                         parent=self).exec()

    def _ai_suggest_model(self):
        """Ask the AI which DEA model best fits the current data."""
        if self._df is None or self._df.empty:
            QMessageBox.information(self, "AI suggest model",
                "Load a dataset first."); return
        roles = self.roles.roles()
        inp = [c for c, r in roles.items() if r in ("Inputs", "Input")]
        out = [c for c, r in roles.items() if r in ("Outputs", "Output")]
        if not inp or not out:
            QMessageBox.information(self, "AI suggest model",
                "Mark at least one Input and one Output column first."); return
        time_col = next((c for c, r in roles.items() if r == "Time"), None)
        is_panel = time_col is not None
        from .widgets.ai_dialog import load_settings
        from ..ai import suggest_model
        import numpy as np
        X = self._df[inp].to_numpy(float)
        Y = self._df[out].to_numpy(float)
        settings = load_settings()
        try:
            txt = suggest_model(X, Y, is_panel=is_panel, settings=settings)
        except Exception as e:
            QMessageBox.critical(self, "AI suggest model failed", str(e))
            return
        self._log_ai("Model recommendation", txt, source="suggest_model")
        from .widgets.ai_dialog import AIResultDialog
        AIResultDialog(text=txt, title="AI - model recommendation",
                         parent=self).exec()

    def _ai_explain_peer(self):
        """Explain why a chosen DMU is (in)efficient using AI."""
        if self._result is None:
            QMessageBox.information(self, "AI explain DMU",
                "Run a model first."); return
        if not hasattr(self._result, "lambdas") or self._result.lambdas is None:
            QMessageBox.information(self, "AI explain DMU",
                "The current result has no lambdas - try a different model."); return
        # Pick which DMU to explain
        from PySide6.QtWidgets import QInputDialog
        names = (self._result.dmu_names
                  or [f"DMU{i+1}" for i in range(len(self._result.efficiency))])
        choice, ok = QInputDialog.getItem(self, "Pick DMU to explain",
                                              "DMU:", names, 0, False)
        if not ok: return
        idx = names.index(choice)
        from .widgets.ai_dialog import load_settings
        from ..ai import explain_peer
        settings = load_settings()
        try:
            txt = explain_peer(self._result, idx,
                                  X=self._plot_data["X"] if self._plot_data else None,
                                  Y=self._plot_data["Y"] if self._plot_data else None,
                                  settings=settings)
        except Exception as e:
            QMessageBox.critical(self, "AI explain DMU failed", str(e))
            return
        self._log_ai(f"DMU explanation: {choice}", txt,
                       source=f"explain_peer:{choice}")
        from .widgets.ai_dialog import AIResultDialog
        AIResultDialog(text=txt, title=f"AI - explain {choice}",
                         parent=self).exec()

    def _ai_generate_yaml(self):
        """Convert a natural-language request into an experiment YAML."""
        from PySide6.QtWidgets import QInputDialog
        request, ok = QInputDialog.getMultiLineText(
            self, "AI generate experiment YAML",
            "Describe the analysis you want\n"
            "(e.g. 'Run BCC input-oriented on hospitals,\n"
            " using doctors and beds as inputs'):",
            "")
        if not ok or not request.strip():
            return
        from .widgets.ai_dialog import load_settings
        from ..ai import generate_yaml
        settings = load_settings()
        try:
            yaml_text = generate_yaml(
                request, df=self._df,
                builtin_dataset_name=self.cb_dataset.currentText()
                if hasattr(self, "cb_dataset")
                and self.cb_dataset.currentText() not in ("(none)", "")
                else None,
                settings=settings)
        except Exception as e:
            QMessageBox.critical(self, "AI generate YAML failed", str(e))
            return
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Save generated YAML", "ai_experiment.yaml",
            "YAML files (*.yaml *.yml)")
        if path:
            with open(path, "w") as f:
                f.write(yaml_text)
            QMessageBox.information(self, "Saved",
                f"YAML saved to:\n{path}\n\n"
                f"Run with:\n  python -m pydeax run \"{path}\"")

    def _open_external_data_dialog(self):
        from .widgets.external_data_dialog import ExternalDataDialog
        dlg = ExternalDataDialog(self)
        if dlg.exec():
            df = dlg.df()
            if df is None or df.empty:
                QMessageBox.warning(self, "External data",
                                      "No data was fetched.")
                return
            src = dlg.source_label().lower()
            self._set_data(df, source=f"{src}-fetch")

    def _open_imputation_dialog(self):
        from .widgets.imputation_dialog import ImputationDialog
        if self.df is None or self.df.empty:
            QMessageBox.information(self, "Missing values",
                "Load a dataset first."); return
        dlg = ImputationDialog(self.df, self)
        if dlg.exec():
            out = dlg.result_df()
            rep = dlg.report()
            if out is None:
                return
            cur_src = getattr(self, "_data_source", "data") or "data"
            method = rep.method if rep is not None else "imputed"
            self._set_data(out, source=f"{cur_src} (imputed: {method})")
            n = rep.n_imputed if rep else 0
            QMessageBox.information(self, "Imputation applied",
                f"Method '{method}' filled {n} cell(s). Dataset updated.")

    def _on_preprocess_committed(self, df, steps: list):
        """Called when the Preprocess tab emits its committed dataset."""
        if df is None or df.empty:
            return
        # Update the preview + roles + downstream WITHOUT re-routing back into
        # the Preprocess tab (set_dataframe on the preprocess tab is skipped).
        self._df = df
        self.preview.setDataFrame(df.head(200))
        self.roles.set_dataframe(df, default_role_map=None,
                                  default_dmu=df.columns[0])
        self._invalidate_downstream()
        n_steps = len(steps)
        self.statusBar().showMessage(
            f"Preprocessed dataset committed ({len(df)} rows, "
            f"{n_steps} step(s)). Continue to Roles.")
        self.tabs.setCurrentIndex(2)  # jump to Roles

    def _open_templates_dialog(self):
        """Browse industry templates and apply one to the session."""
        from .widgets.templates_dialog import TemplatesDialog
        dlg = TemplatesDialog(self)
        dlg.apply_template.connect(self._apply_template)
        dlg.exec()

    def _apply_template(self, t):
        """Load a template's sample dataset, set roles + model.

        ``t`` is an IndustryTemplate. We:
        1. Load the bundled sample dataset.
        2. Push it into self._df + roles via _set_data.
        3. Override roles to match the template (DMU column, inputs,
           outputs, intermediates).
        4. Switch the Model dropdown to the suggested model.
        5. Jump to the Roles tab so the user can review.
        """
        try:
            df = t.load_sample()
        except Exception as e:
            QMessageBox.critical(self, "Template", f"Failed to load "
                                                      f"sample data: {e}")
            return
        # Set the data
        self._set_data(df, source=f"template:{t.name}")
        # Override roles per template
        try:
            self.roles.set_dataframe(df,
                                       default_role_map=None,
                                       default_dmu="DMU")
            for col in t.inputs:
                if col in df.columns:
                    self.roles._programmatic_move(col, "Inputs")
            for col in t.outputs:
                if col in df.columns:
                    self.roles._programmatic_move(col, "Outputs")
            for col in t.intermediates:
                if col in df.columns:
                    self.roles._programmatic_move(col, "Intermediates")
        except Exception as e:
            self.statusBar().showMessage(
                f"Template loaded but role assignment failed: {e}")
        # Map suggested model name -> GUI dropdown label
        model_label_map = {
            "ccr": "CCR (CRS)", "bcc": "BCC (VRS)",
            "nirs": "NIRS", "ndrs": "NDRS", "fdh": "FDH",
            "additive": "Additive", "ddf": "DDF",
            "sbm": "SBM (VRS)" if t.suggested_rts == "vrs" else "SBM (CRS)",
            "super_efficiency": "Super-efficiency CRS",
            "super_sbm": "Super-SBM",
            "cross_efficiency": "Cross-efficiency",
        }
        gui_label = model_label_map.get(t.suggested_model)
        if gui_label is not None:
            for i in range(self.cb_model.count()):
                if self.cb_model.itemData(i) == gui_label:
                    self.cb_model.setCurrentIndex(i)
                    break
        if t.suggested_orientation in ("input", "output", "non-oriented"):
            for i in range(self.cb_orient.count()):
                if self.cb_orient.itemText(i) == t.suggested_orientation:
                    self.cb_orient.setCurrentIndex(i)
                    break
        self.statusBar().showMessage(
            f"Loaded template '{t.title}' - "
            f"{len(df)} rows, model {t.suggested_model}-"
            f"{t.suggested_orientation}-{t.suggested_rts}. "
            f"Review roles and click Run.")
        # Jump to Roles tab
        self.tabs.setCurrentIndex(2)

    def _open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open data", "",
            "All supported (*.csv *.xlsx *.xls *.dta *.sas7bdat *.sav *.tsv);;"
            "CSV / TSV (*.csv *.tsv);;"
            "Excel (*.xlsx *.xls);;"
            "Stata (*.dta);;SAS (*.sas7bdat);;SPSS (*.sav);;"
            "All files (*)")
        if not path:
            return
        try:
            ext = path.lower().rsplit(".", 1)[-1]
            if ext in ("xls", "xlsx"):
                df = pd.read_excel(path)
            elif ext == "tsv":
                df = pd.read_csv(path, sep="\t")
            elif ext == "dta":
                from ..io import read_stata
                df = read_stata(path)
            elif ext == "sas7bdat":
                from ..io import read_sas
                df = read_sas(path)
            elif ext == "sav":
                from ..io import read_spss
                df = read_spss(path)
            else:
                df = pd.read_csv(path)
        except ImportError as e:
            QMessageBox.warning(self, "Missing dependency",
                f"{e}\n\nFor Stata/SAS/SPSS support install:\n"
                f"  pip install pyreadstat")
            return
        except Exception as e:
            QMessageBox.critical(self, "Open failed", str(e)); return
        self._set_data(df, source=Path(path).name)
        self._add_recent(path)

    def _load_builtin(self, name: str):
        if not name or name == "(none)":
            return
        loaders = {
            "charnes1978":      load_charnes1978,
            "charnes1981":      load_charnes1981,
            "banker1984":       load_banker1984,
            "sherman_gold_1985": load_sherman_gold_1985,
            "hospitals":        load_hospitals,
            "banks":            load_banks,
            "universities":     load_universities,
            "airlines":         load_airlines,
            "insurance":        load_insurance,
            "electricity":      load_electricity,
            "farms":            load_farms,
            "countries_eu":     load_countries_eu,
            "panel_hospitals":  load_panel_hospitals,
        }
        if name not in loaders:
            return
        df = loaders[name]().reset_index()
        hints = self._builtin_role_hints(name, df)
        self._set_data(df, source=name, role_hints=hints)

    def _builtin_role_hints(self, name, df):
        def by_prefix():
            hints = {df.columns[0]: "DMU"}
            for c in df.columns[1:]:
                low = c.lower()
                if low.startswith("x"):
                    hints[c] = "Inputs"
                elif low.startswith("y"):
                    hints[c] = "Outputs"
                elif low.startswith("z"):
                    hints[c] = "Intermediates"
            return hints
        if name == "charnes1981":
            h = by_prefix(); h["group"] = "Non-discretionary"; return h
        if name == "banker1984":
            return {df.columns[0]: "DMU", "x": "Inputs", "y": "Outputs"}
        if name == "electricity":
            h = by_prefix(); h["y_co2_kt"] = "Undesirable"; return h
        if name == "panel_hospitals":
            return {"DMU": "DMU", "Time": "Time",
                    "x_doctors": "Inputs", "x_beds": "Inputs",
                    "y_outpatients": "Outputs", "y_inpatients": "Outputs"}
        if name == "countries_eu":
            return {df.columns[0]: "DMU",
                    "country": "Non-discretionary",
                    "x_capital_pct_gdp": "Inputs",
                    "x_labour_pct_pop": "Inputs",
                    "x_rd_pct_gdp": "Inputs",
                    "y_gdp_per_capita_kusd": "Outputs",
                    "y_export_pct_gdp": "Outputs",
                    "y_innovation_index": "Outputs"}
        return by_prefix()

    def _set_data(self, df: pd.DataFrame, source: str = "", role_hints: dict = None):
        self._df = df
        self.preview.setDataFrame(df.head(200))
        self.roles.set_dataframe(df, default_role_map=role_hints,
                                  default_dmu=df.columns[0])
        # Populate the dataset info card if this is a built-in dataset
        info = get_dataset_info(source)
        if info and info.get("description") != "(no description available)":
            html = []
            html.append(f"<b style=\"color:{ACCENT};font-size:11pt;\">"
                         + info.get("full_name", source) + "</b>")
            year = info.get("year")
            if year:
                html.append(f" &middot; <i>{year}</i>")
            html.append("<br>")
            if info.get("domain"):
                html.append(f"<b>Domain:</b> {info['domain']} &nbsp;&middot;&nbsp; ")
            html.append(f"<b>{info.get('n_dmus', '?')}</b> DMUs &middot; "
                         f"<b>{info.get('n_inputs', '?')}</b> inputs &middot; "
                         f"<b>{info.get('n_outputs', '?')}</b> outputs")
            html.append("<br><br>")
            html.append(info.get("description", ""))
            if info.get("suggested"):
                html.append(f"<br><br><b>Suggested role assignment:</b><br>"
                             f"<i>{info['suggested']}</i>")
            if info.get("reference"):
                html.append(f"<br><br><span style=\"color:#5B6776;font-size:9pt;\">"
                             f"<b>Reference:</b> {info['reference']}</span>")
            self.lbl_info.setText("".join(html))
        else:
            self.lbl_info.setText(
                f"Loaded <b>{len(df)}</b> rows from <b>{source}</b>. "
                "Custom dataset - no metadata available.")
        # Invalidate any previous DEA result and downstream tabs
        self._invalidate_downstream()
        # Hand a copy to the Preprocess tab and decide where to jump:
        #   - If the data has missing or negative numeric values, jump to Preprocess.
        #   - Otherwise, jump straight to Roles.
        self.preprocess_tab.set_dataframe(df)
        if self.preprocess_tab.needs_attention():
            self.tabs.setCurrentIndex(1)  # Preprocess
            self.statusBar().showMessage(
                f"Loaded {len(df)} rows from {source} - "
                "missing or negative values detected, please preprocess.")
        else:
            self.tabs.setCurrentIndex(2)  # Roles
            self.statusBar().showMessage(
                f"Loaded {len(df)} rows from {source}")
        return
        # Default jump after loading: now handled below (preprocessing-aware)


    def _invalidate_downstream(self):
        """When new data is loaded, blank out everything that depended on
        the previous DEA result."""
        import pandas as _pd
        self._result = None
        self._plot_data = None
        # KPIs
        for k in (self.kpi_n, self.kpi_mean, self.kpi_efficient,
                  self.kpi_min, self.kpi_model):
            self._set_kpi(k, "-")
        # Results table
        try:
            self.tbl_results.setDataFrame(_pd.DataFrame())
        except Exception:
            pass
        # All chart panels in Results sub-tabs
        for plot in (self.plot_bar, self.plot_hist, self.plot_frontier,
                     self.plot_ref, self.plot_slacks):
            try:
                plot.replot()  # callbacks see self._result is None and show placeholder
            except Exception:
                pass
        # Stats and Report tabs - hand them a fresh blank state
        try:
            self.stats_panel.set_data(None, _pd.DataFrame(), {}, "")
        except Exception:
            pass
        try:
            self.report_tab.set_data(None, _pd.DataFrame(), dataset_name="")
        except Exception:
            pass
        # Log
        try:
            self.txt_log.append("(data changed - previous results cleared)")
        except Exception:
            pass

    # ==================================================================
    # Run model
    # ==================================================================
    def _run_model(self):
        if self._df is None:
            QMessageBox.warning(self, "No data", "Load a dataset first."); return
        roles = self.roles.roles()
        ins  = [c for c, r in roles.items() if r == "Inputs"]
        outs = [c for c, r in roles.items() if r == "Outputs"]
        intr = [c for c, r in roles.items() if r == "Intermediates"]
        dmu_col = self.roles.dmu_column()
        if not ins or not outs:
            QMessageBox.warning(self, "Roles",
                                "Please assign at least one Input and one Output column."); return

        df = self._df.set_index(dmu_col) if dmu_col and dmu_col in self._df.columns else self._df
        try:
            X = df[ins].to_numpy(float); Y = df[outs].to_numpy(float)
            Z = df[intr].to_numpy(float) if intr else None
        except Exception as e:
            QMessageBox.critical(self, "Numeric error",
                                 f"Could not convert columns to numbers:\n{e}"); return
        names = df.index.astype(str).tolist()

        kind = self._current_model_code()
        ori = self.cb_orient.currentText()
        self.txt_log.append(f"> {kind} ({ori}) on {len(names)} DMUs ; "
                            f"inputs={ins} ; outputs={outs}")
        QApplication.processEvents()

        try:
            res = self._dispatch(kind, X, Y, Z, names, ins, outs, ori)
        except Exception as e:
            QMessageBox.critical(self, "Solver error", str(e))
            self.txt_log.append(f"   x ERROR: {e}"); return

        self._result = res
        self._refresh_results(X, Y, ins, outs, names)
        from .._result import MalmquistResult as _MR
        from .._result import DEAResult as _DR
        if isinstance(res, _MR):
            # Wrap mean MI per DMU as a faux DEAResult so the existing stats /
            # report machinery still works on a meaningful summary metric.
            mi_mean = np.nanmean(res.mi, axis=1)
            wrap = _DR(
                efficiency=mi_mean,
                model=f"Malmquist mean MI ({res.mi.shape[1]} period transitions)",
                orientation="non-oriented",
                dmu_names=res.dmu_names or [f"DMU{i+1}" for i in range(len(mi_mean))],
            )
            wrap.extra["malmquist"] = res
            wrap.extra["mean_mi"] = mi_mean
            wrap.extra["mean_ec"] = np.nanmean(res.ec, axis=1)
            wrap.extra["mean_tc"] = np.nanmean(res.tc, axis=1)
            try:
                # Build df with summary columns aligned to DMU order
                summary_df = self._df.copy()
                if dmu_col and dmu_col in summary_df.columns:
                    pass
                # Aggregate panel df by DMU (mean of inputs/outputs)
                if dmu_col and dmu_col in self._df.columns:
                    agg = self._df.groupby(dmu_col).mean(numeric_only=True).reset_index()
                else:
                    agg = self._df
                self.stats_panel.set_data(wrap, agg, roles, dmu_col)
                self.txt_log.append("   (Stats: showing mean MI per DMU averaged "
                                     "across periods)")
            except Exception as e:
                self.txt_log.append(f"   (Stats panel update failed: {e})")
            try:
                ds_name = self.cb_dataset.currentText() if self.cb_dataset.currentText() != '(none)' else ''
                self.report_tab.set_data(wrap, self._df, dataset_name=ds_name)
            except Exception as e:
                self.txt_log.append(f"   (Report tab update failed: {e})")
        else:
            try:
                self.stats_panel.set_data(res, self._df, roles, dmu_col)
            except Exception as e:
                self.txt_log.append(f"   (Stats panel update failed: {e})")
            try:
                ds_name = self.cb_dataset.currentText() if self.cb_dataset.currentText() != '(none)' else ''
                self.report_tab.set_data(res, self._df, dataset_name=ds_name)
            except Exception as e:
                self.txt_log.append(f"   (Report tab update failed: {e})")
        from .._result import MalmquistResult as _MR2
        if isinstance(res, _MR2):
            mi = res.mi[~np.isnan(res.mi)]
            self.txt_log.append(
                f"   ok done - Malmquist MI: mean={mi.mean():.4f} "
                f"(>{1.0:.0f} = productivity gain)")
        else:
            eff = np.asarray(res.efficiency, float)
            eff = eff[~np.isnan(eff)]
            if len(eff):
                self.txt_log.append(
                    f"   ok done - mean={eff.mean():.4f} min={eff.min():.4f} "
                    f"max={eff.max():.4f} efficient={int(np.sum(np.abs(eff-1)<1e-6))}")
        self.tabs.setCurrentIndex(4)

    def _wrap_dict_result(self, d, model_name, names, in_n, out_n,
                            orientation="non-oriented"):
        """Wrap a dict-returning model into a DEAResult-like for the
        existing _refresh_results code."""
        from .._result import DEAResult
        eff = np.asarray(d["efficiency"], dtype=float)
        res = DEAResult(efficiency=eff, model=model_name,
                        orientation=orientation,
                        dmu_names=names,
                        input_names=in_n, output_names=out_n)
        res.extra = {k: v for k, v in d.items() if k != "efficiency"}
        return res

    def _dispatch(self, kind, X, Y, Z, names, in_n, out_n, ori):
        kw = dict(dmu_names=names, input_names=in_n, output_names=out_n)
        if kind == "CCR (CRS)":   return ccr(X, Y, orientation=ori, **kw)
        if kind == "BCC (VRS)":   return bcc(X, Y, orientation=ori, **kw)
        if kind == "NIRS":        return nirs(X, Y, orientation=ori, **kw)
        if kind == "NDRS":        return ndrs(X, Y, orientation=ori, **kw)
        if kind == "FDH":         return fdh(X, Y, orientation=ori, **kw)
        if kind == "Additive":    return additive(X, Y, **kw)
        if kind == "SBM (CRS)":   return sbm(X, Y, rts="crs", orientation="non-oriented", **kw)
        if kind == "SBM (VRS)":   return sbm(X, Y, rts="vrs", orientation="non-oriented", **kw)
        if kind == "DDF":         return ddf(X, Y, **kw)
        if kind == "Super-efficiency CRS":
            return super_efficiency(X, Y, orientation=ori, **kw)
        if kind == "Super-SBM":
            # Always VRS for super-SBM. Under CRS lambda is unbounded
            # which can blow up the LP for output orientation.
            return super_sbm(X, Y, orientation=ori, rts="vrs", **kw)
        if kind == "Cross-efficiency":
            return cross_efficiency(X, Y, secondary="benevolent", **kw)
        if kind == "Game cross-efficiency":
            d = game_cross_efficiency(X, Y, max_iter=15, tol=1e-5)
            return self._wrap_dict_result(d, "Game cross-efficiency",
                                            names, in_n, out_n, ori)
        if kind == "CSW (aggregate)":
            d = csw_aggregate(X, Y)
            return self._wrap_dict_result(d, "CSW (aggregate)",
                                            names, in_n, out_n, ori)
        if kind == "CSW (maxmin)":
            d = csw_max_min(X, Y, tol=1e-5)
            return self._wrap_dict_result(d, "CSW (maxmin)",
                                            names, in_n, out_n, ori)
        if kind == "Order-m (robust)":
            return order_m(X, Y, m=min(20, X.shape[0] - 1), B=200,
                            orientation=ori, random_state=0, **kw)
        if kind == "Order-alpha (robust)":
            return order_alpha(X, Y, alpha=0.95, orientation=ori, **kw)
        if kind == "RDM (negative data)":
            return rdm(X, Y, rts="vrs", **kw)
        if kind == "Modified SBM (negative data)":
            return modified_sbm(X, Y, rts="vrs",
                                 orientation="non-oriented", **kw)
        if kind == "Two-stage (Kao-Hwang)":
            if Z is None: raise ValueError("Mark at least one Intermediate column.")
            return two_stage_relational(X, Z, Y, **kw)
        if kind == "Three-stage (Fried)":
            if Z is None: raise ValueError("Mark environmental variables as Intermediate.")
            return three_stage(X, Y, Z, orientation=ori, **kw)
        if kind == "Fuzzy alpha-cut":
            Xf = np.stack([0.95 * X, X, 1.05 * X], axis=-1)
            Yf = np.stack([0.95 * Y, Y, 1.05 * Y], axis=-1)
            return fuzzy_alpha_cut(Xf, Yf, alpha=self.sb_alpha.value(),
                                    orientation=ori, dmu_names=names)
        if kind == "Simar-Wilson bootstrap":
            return simar_wilson_bootstrap(X, Y, B=self.sb_b.value(),
                                           orientation=ori, dmu_names=names)
        # ---- panel models ----
        if kind in ("Malmquist (panel)",
                     "Hicks-Moorsteen (panel)",
                     "Fare-Primont TFP (panel)",
                     "Window analysis (panel)",
                     "Dynamic DEA (panel)",
                     "Dynamic SBM (panel)"):
            return self._dispatch_panel(kind, in_n, out_n, ori)
        raise ValueError(f"Unknown model: {kind}")

    def _dispatch_panel(self, kind, in_n, out_n, ori):
        """Pivot the long-format DataFrame using the Time role and run a
        panel model. Returns either a DEAResult (window/dynamic) or a
        MalmquistResult."""
        roles = self.roles.roles()
        time_col = next((c for c, r in roles.items() if r == "Time"), None)
        if time_col is None:
            raise ValueError("Panel models require a Time role - mark a column as Time.")
        dmu_col = self.roles.dmu_column()
        if dmu_col is None or self._df is None:
            raise ValueError("Need a DMU column and loaded data.")
        df = self._df
        if dmu_col not in df.columns or time_col not in df.columns:
            raise ValueError(f"DMU column '{dmu_col}' or Time column '{time_col}' "
                              "not in data.")
        periods = sorted(df[time_col].unique())
        dmus = sorted(df[dmu_col].unique())
        panel_X, panel_Y = [], []
        intr = [c for c, r in roles.items() if r == "Intermediates"]
        panel_Z = []
        for t in periods:
            sub = df[df[time_col] == t].set_index(dmu_col).reindex(dmus)
            panel_X.append(sub[in_n].to_numpy(float))
            panel_Y.append(sub[out_n].to_numpy(float))
            if intr:
                panel_Z.append(sub[intr].to_numpy(float))
        if kind == "Malmquist (panel)":
            return malmquist(panel_X, panel_Y,
                              dmu_names=[str(d) for d in dmus],
                              period_names=[f"{periods[t]}->{periods[t+1]}"
                                             for t in range(len(periods) - 1)])
        if kind == "Hicks-Moorsteen (panel)":
            df_hm = hicks_moorsteen(panel_X, panel_Y, rts="vrs",
                                      dmu_names=[str(d) for d in dmus],
                                      period_names=[str(p) for p in periods])
            from .._result import DEAResult
            mean_eff = df_hm.groupby("DMU")["HM"].mean().reindex(
                [str(d) for d in dmus]).to_numpy(float)
            res = DEAResult(efficiency=mean_eff,
                             model="Hicks-Moorsteen (mean across periods)",
                             orientation=ori, dmu_names=[str(d) for d in dmus],
                             input_names=in_n, output_names=out_n)
            res.extra["hm_long"] = df_hm
            return res
        if kind == "Fare-Primont TFP (panel)":
            df_fp = fare_primont(panel_X, panel_Y, rts="crs",
                                   dmu_names=[str(d) for d in dmus],
                                   period_names=[str(p) for p in periods])
            from .._result import DEAResult
            mean_eff = df_fp.groupby("DMU")["TFP"].mean().reindex(
                [str(d) for d in dmus]).to_numpy(float)
            res = DEAResult(efficiency=mean_eff,
                             model="Fare-Primont (mean TFP across periods)",
                             orientation=ori, dmu_names=[str(d) for d in dmus],
                             input_names=in_n, output_names=out_n)
            res.extra["fp_long"] = df_fp
            return res
        if kind == "Dynamic SBM (panel)":
            if not panel_Z:
                raise ValueError(
                    "Dynamic SBM needs at least one Intermediate column "
                    "(the carry-over variable).")
            # Use first intermediate column as the carry-over; build C
            # of shape (n, T-1): we use the value at period t as the
            # carry from t to t+1.
            n_dmus = len(dmus); T = len(periods)
            C = np.zeros((n_dmus, T - 1))
            for g in range(T - 1):
                C[:, g] = panel_Z[g][:, 0]   # first intermediate col
            d = dynamic_sbm(panel_X, panel_Y, C, carry_type="free",
                              rts="vrs",
                              dmu_names=[str(x) for x in dmus],
                              period_names=[str(p) for p in periods])
            from .._result import DEAResult
            res = DEAResult(efficiency=d["efficiency"],
                             model="Dynamic SBM (carry: free)",
                             orientation=ori, dmu_names=[str(x) for x in dmus],
                             input_names=in_n, output_names=out_n)
            res.extra = {k: v for k, v in d.items() if k != "efficiency"}
            return res
        if kind == "Window analysis (panel)":
            df_out = window_analysis(panel_X, panel_Y, window=min(3, len(periods)),
                                       model="ccr", orientation=ori,
                                       dmu_names=[str(d) for d in dmus],
                                       period_names=[str(p) for p in periods])
            # Wrap into a faux DEAResult-like for downstream compatibility
            from .._result import DEAResult
            import numpy as _np
            mean_eff = df_out.groupby("DMU")["efficiency"].mean().reindex(
                [str(d) for d in dmus]).to_numpy()
            res = DEAResult(efficiency=mean_eff,
                             model=f"Window ({len(periods)}p, w={min(3, len(periods))})",
                             orientation=ori, dmu_names=[str(d) for d in dmus],
                             input_names=in_n, output_names=out_n)
            res.extra["window_long"] = df_out
            return res
        if kind == "Dynamic DEA (panel)":
            if not panel_Z:
                raise ValueError("Dynamic DEA needs at least one Intermediate "
                                  "column (the carry-over variable).")
            return dynamic_dea(panel_X, panel_Y, panel_Z,
                                orientation=ori,
                                dmu_names=[str(d) for d in dmus])
        raise ValueError(kind)

    # ==================================================================
    # Refresh results
    # ==================================================================
    def _refresh_results(self, X, Y, in_names, out_names, names):
        res = self._result
        # MalmquistResult is special - use its own to_frame and skip plot updates
        from .._result import MalmquistResult
        if isinstance(res, MalmquistResult):
            self._set_kpi(self.kpi_n, res.mi.shape[0])
            self._set_kpi(self.kpi_mean, f"{np.nanmean(res.mi):.4f}")
            self._set_kpi(self.kpi_min, f"{np.nanmin(res.mi):.4f}")
            self._set_kpi(self.kpi_efficient, "-")
            self._set_kpi(self.kpi_model, "Malmquist")
            self.tbl_results.setDataFrame(res.to_frame().round(4))
            # All other plot panels show "Run" placeholder
            self._plot_data = None
            for plot in (self.plot_bar, self.plot_hist, self.plot_frontier,
                          self.plot_ref, self.plot_slacks):
                try: plot.replot()
                except Exception: pass
            return
        eff = np.asarray(res.efficiency, float)
        valid = eff[~np.isnan(eff)]
        self._set_kpi(self.kpi_n,         len(eff))
        self._set_kpi(self.kpi_mean,      f"{valid.mean():.4f}" if len(valid) else "-")
        self._set_kpi(self.kpi_min,       f"{valid.min():.4f}"  if len(valid) else "-")
        self._set_kpi(self.kpi_efficient, int(np.sum(np.abs(eff - 1) < 1e-6)))
        self._set_kpi(self.kpi_model,     res.model)
        self._plot_data = dict(X=X, Y=Y, in_names=in_names, out_names=out_names, names=names)
        self.tbl_results.setDataFrame(res.to_frame())
        # Stash payloads for the Plotly button on each PlotPanel
        self.plot_bar.set_plotly_data(efficiency=eff, dmu_names=names)
        self.plot_hist.set_plotly_data(efficiency=eff, dmu_names=names)
        self.plot_frontier.set_plotly_data(X=X, Y=Y, efficiency=eff,
                                              dmu_names=names)
        self.plot_ref.set_plotly_data(result=res, dmu_names=names)
        # Slacks payload: pass the current DMU index (default 0) and result
        self.plot_slacks.set_plotly_data(result=res, dmu_index=0,
                                            dmu_names=names,
                                            input_names=in_names,
                                            output_names=out_names)
        self.plot_bar.replot()
        self.plot_hist.replot()
        self.plot_frontier.replot()
        self.plot_ref.replot()
        self.plot_slacks.replot()

    # ------------------------------------------------------------------ plot callbacks
    def _cb_bar(self, ax, opts):
        if self._result is None:
            ax.text(0.5, 0.5, "Run a model to see results", ha="center", va="center",
                    transform=ax.transAxes); return
        from .._result import MalmquistResult as _MR
        if isinstance(self._result, _MR):
            # Show MEAN MI per DMU as a horizontal bar; > 1 means productivity gain.
            mres = self._result
            mi_mean = np.nanmean(mres.mi, axis=1)
            names = mres.dmu_names or [f"DMU{i+1}" for i in range(len(mi_mean))]
            order = np.argsort(mi_mean)
            primary = opts["color"]; secondary = opts.get("color2", primary)
            colors = [secondary if v >= 1 else primary for v in mi_mean[order]]
            bars = ax.barh(np.arange(len(mi_mean)), mi_mean[order], color=colors,
                            edgecolor="white")
            ax.set_yticks(np.arange(len(mi_mean)))
            ax.set_yticklabels([names[i] for i in order],
                                fontsize=opts["fontsize"] - 1)
            ax.axvline(1.0, color="#0E4D64", linestyle="--", lw=1)
            ax.set_xlabel(opts["xlabel"] or "Mean Malmquist index")
            ax.set_ylabel(opts["ylabel"] or "DMU")
            if not opts["title"]:
                ax.set_title("Mean Malmquist productivity index per DMU",
                              fontsize=opts["fontsize"] + 2, fontweight="bold")
            if opts["labels"]:
                for bar, v in zip(bars, mi_mean[order]):
                    ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                            f"{v:.3f}", va="center", fontsize=opts["fontsize"] - 2)
            return
        eff = np.asarray(self._result.efficiency, float)
        names = self._result.dmu_names or [f"DMU{i+1}" for i in range(len(eff))]
        order = np.argsort(eff)
        primary = opts["color"]; secondary = opts.get("color2", primary)
        is_eff = np.abs(eff - 1.0) < 1e-6
        colors = [secondary if is_eff[i] else primary for i in order]
        bars = ax.barh(np.arange(len(eff)), eff[order], color=colors, edgecolor="white")
        ax.set_yticks(np.arange(len(eff)))
        ax.set_yticklabels([names[i] for i in order], fontsize=opts["fontsize"] - 1)
        ax.axvline(1.0, color="#0E4D64", linestyle="--", lw=1)
        if opts["labels"]:
            for bar, v in zip(bars, eff[order]):
                ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                        f"{v:.3f}", va="center", fontsize=opts["fontsize"] - 2)

    def _cb_hist(self, ax, opts):
        if self._result is None: return
        show_mean = opts.get("show_mean", True)
        from .._result import MalmquistResult as _MR
        if isinstance(self._result, _MR):
            # Distribution of all (DMU, period) MI observations, plus mean line
            mi = self._result.mi.flatten()
            mi = mi[~np.isnan(mi)]
            primary = opts["color"]; secondary = opts.get("color2", primary)
            ax.hist(mi, bins=15, color=primary, edgecolor="white", alpha=0.85)
            ax.axvline(1.0, color="#0E4D64", linestyle="--", lw=1,
                        label="MI = 1 (no change)")
            if show_mean:
                ax.axvline(mi.mean(), color=secondary, lw=2,
                            label=f"mean = {mi.mean():.3f}")
            ax.set_xlabel(opts["xlabel"] or "Malmquist index")
            ax.set_ylabel(opts["ylabel"] or "Count (DMU x period)")
            if not opts["title"]:
                ax.set_title("Distribution of Malmquist MI",
                              fontsize=opts["fontsize"] + 2, fontweight="bold")
            return
        eff = np.asarray(self._result.efficiency, float)
        eff = eff[~np.isnan(eff)]
        primary = opts["color"]; secondary = opts.get("color2", primary)
        ax.hist(eff, bins=15, color=primary, edgecolor="white", alpha=0.85)
        if show_mean:
            ax.axvline(eff.mean(), color=secondary, lw=2,
                        label=f"mean = {eff.mean():.3f}")
        if opts["labels"]:
            from matplotlib.patches import Rectangle
            for patch in ax.patches:
                if isinstance(patch, Rectangle) and patch.get_height() > 0:
                    ax.text(patch.get_x() + patch.get_width() / 2,
                            patch.get_height(), f"{int(patch.get_height())}",
                            ha="center", va="bottom", fontsize=opts["fontsize"] - 2)

    def _cb_frontier(self, ax, opts):
        if self._result is None or not getattr(self, "_plot_data", None): return
        from .._result import MalmquistResult as _MR
        if isinstance(self._result, _MR):
            # For Malmquist we plot MI over time per DMU (line plot).
            mres = self._result
            names = mres.dmu_names or [f"DMU{i+1}" for i in range(mres.mi.shape[0])]
            periods = (mres.period_names or
                       [f"t{i+1}" for i in range(mres.mi.shape[1])])
            primary = opts["color"]; secondary = opts.get("color2", primary)
            for i, name in enumerate(names):
                ax.plot(range(mres.mi.shape[1]), mres.mi[i], marker="o",
                         label=name, alpha=0.7)
            ax.axhline(1.0, color="#0E4D64", linestyle="--", lw=1)
            ax.set_xticks(range(mres.mi.shape[1]))
            ax.set_xticklabels(periods, rotation=30, ha="right",
                                fontsize=opts["fontsize"] - 1)
            ax.set_xlabel(opts["xlabel"] or "Period transition")
            ax.set_ylabel(opts["ylabel"] or "Malmquist index")
            if not opts["title"]:
                ax.set_title("Malmquist MI over time, per DMU",
                              fontsize=opts["fontsize"] + 2, fontweight="bold")
            if opts["legend"]:
                ax.legend(fontsize=max(6, opts["fontsize"] - 3),
                           loc="best", ncol=max(1, len(names) // 8))
            return
        X = self._plot_data["X"]; Y = self._plot_data["Y"]
        eff = np.asarray(self._result.efficiency, float)
        is_eff = np.abs(eff - 1.0) < 1e-6
        primary = opts["color"]; secondary = opts.get("color2", primary)
        if X.ndim == 1: X = X.reshape(-1, 1)
        if Y.ndim == 1: Y = Y.reshape(-1, 1)
        if X.shape[1] == 1 and Y.shape[1] == 1:
            x = X[:, 0]; y = Y[:, 0]
            ax.scatter(x[~is_eff], y[~is_eff], color=primary, s=50, label="inefficient")
            ax.scatter(x[is_eff], y[is_eff], color=secondary, s=80, edgecolor="black",
                       label="efficient", zorder=3)
            if is_eff.any():
                ratio = (y[is_eff] / x[is_eff]).max()
                xs = np.linspace(0, x.max() * 1.05, 50)
                ax.plot(xs, ratio * xs, color=secondary, lw=1.5, label="CRS frontier")
            ax.set_xlabel(opts["xlabel"] or "Input")
            ax.set_ylabel(opts["ylabel"] or "Output")
            if opts["legend"]: ax.legend(fontsize=opts["fontsize"] - 1)
            return
        if X.shape[1] == 2 and Y.shape[1] == 1:
            x1 = X[:, 0]; x2 = X[:, 1]; y = Y[:, 0]
            nx1 = x1 / y; nx2 = x2 / y
            ax.scatter(nx1[~is_eff], nx2[~is_eff], color=primary, s=50, label="inefficient")
            ax.scatter(nx1[is_eff], nx2[is_eff], color=secondary, s=80, edgecolor="black",
                       label="efficient", zorder=3)
            if is_eff.sum() >= 2:
                order = np.lexsort((nx2[is_eff], nx1[is_eff]))
                ax.plot(nx1[is_eff][order], nx2[is_eff][order], color=secondary, lw=1.5)
            ax.set_xlabel(opts["xlabel"] or "x1 / y")
            ax.set_ylabel(opts["ylabel"] or "x2 / y")
            if opts["legend"]: ax.legend(fontsize=opts["fontsize"] - 1)
            return
        if X.shape[1] == 1 and Y.shape[1] == 2:
            x = X[:, 0]; y1 = Y[:, 0]; y2 = Y[:, 1]
            ny1 = y1 / x; ny2 = y2 / x
            ax.scatter(ny1[~is_eff], ny2[~is_eff], color=primary, s=50, label="inefficient")
            ax.scatter(ny1[is_eff], ny2[is_eff], color=secondary, s=80, edgecolor="black",
                       label="efficient", zorder=3)
            if is_eff.sum() >= 2:
                order = np.lexsort((-ny2[is_eff], -ny1[is_eff]))
                ax.plot(ny1[is_eff][order], ny2[is_eff][order], color=secondary, lw=1.5)
            ax.set_xlabel(opts["xlabel"] or "y1 / x")
            ax.set_ylabel(opts["ylabel"] or "y2 / x")
            if opts["legend"]: ax.legend(fontsize=opts["fontsize"] - 1)
            return
        ax.text(0.5, 0.5, "Frontier plot requires 1x1, 2x1 or 1x2 inputs/outputs.",
                ha="center", va="center", transform=ax.transAxes)

    def _cb_refset(self, ax, opts):
        if self._result is None: return
        from .._result import MalmquistResult as _MR
        if isinstance(self._result, _MR):
            # For Malmquist we show heatmap of MI per DMU x period
            from matplotlib.colors import LinearSegmentedColormap, to_rgb
            mres = self._result
            names = mres.dmu_names or [f"DMU{i+1}" for i in range(mres.mi.shape[0])]
            periods = (mres.period_names or
                       [f"t{i+1}" for i in range(mres.mi.shape[1])])
            # diverging colormap centred on 1
            cmap = "RdYlGn"
            data = mres.mi
            vmax = max(abs(np.nanmax(data) - 1.0), abs(1.0 - np.nanmin(data)))
            vmax = max(vmax, 0.05)
            im = ax.imshow(data, aspect="auto", cmap=cmap,
                            vmin=1 - vmax, vmax=1 + vmax)
            ax.set_xticks(np.arange(len(periods)))
            ax.set_xticklabels(periods, rotation=30, ha="right",
                                fontsize=opts["fontsize"] - 1)
            ax.set_yticks(np.arange(len(names)))
            ax.set_yticklabels(names, fontsize=opts["fontsize"] - 1)
            ax.figure.colorbar(im, ax=ax, label="MI (1 = no change)")
            if not opts["title"]:
                ax.set_title("Malmquist MI heatmap (DMU x period)",
                              fontsize=opts["fontsize"] + 2, fontweight="bold")
            # annotate cells
            if opts["labels"]:
                for i in range(data.shape[0]):
                    for j in range(data.shape[1]):
                        v = data[i, j]
                        if np.isfinite(v):
                            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                                     fontsize=max(6, opts["fontsize"] - 3),
                                     color="white" if abs(v - 1) > vmax * 0.6 else "black")
            return
        if self._result.lambdas is None:
            ax.text(0.5, 0.5, "This model does not return lambda.",
                    ha="center", va="center", transform=ax.transAxes); return
        from matplotlib.colors import LinearSegmentedColormap, to_rgb
        L = np.asarray(self._result.lambdas, float)
        n = L.shape[0]
        names = self._result.dmu_names or [f"DMU{i+1}" for i in range(n)]
        max_dmus = 30
        if n > max_dmus:
            order = np.argsort(self._result.efficiency)[:max_dmus]
            L = L[order]; row_names = [names[i] for i in order]
        else:
            row_names = names
        col_names = names
        c1 = to_rgb("#FFFFFF"); c2 = to_rgb(opts["color"])
        cmap = LinearSegmentedColormap.from_list("pydeax_seq", [c1, c2])
        im = ax.imshow(L, aspect="auto", cmap=cmap, vmin=0)
        ax.set_xticks(np.arange(L.shape[1]))
        ax.set_xticklabels(col_names, rotation=90, fontsize=opts["fontsize"] - 2)
        ax.set_yticks(np.arange(L.shape[0]))
        ax.set_yticklabels(row_names, fontsize=opts["fontsize"] - 2)
        cbar = self.plot_ref.fig.colorbar(im, ax=ax)
        cbar.set_label("lambda weight", fontsize=opts["fontsize"] - 1)

    def _cb_slacks(self, ax, opts):
        if self._result is None: return
        from .._result import MalmquistResult as _MR
        if isinstance(self._result, _MR):
            # Show EC vs TC decomposition as stacked bars per DMU (mean values)
            mres = self._result
            names = mres.dmu_names or [f"DMU{i+1}" for i in range(mres.mi.shape[0])]
            ec_mean = np.nanmean(mres.ec, axis=1)
            tc_mean = np.nanmean(mres.tc, axis=1)
            order = np.argsort(np.nanmean(mres.mi, axis=1))
            primary = opts["color"]; secondary = opts.get("color2", primary)
            x = np.arange(len(names))
            ax.bar(x, ec_mean[order], color=primary, label="Efficiency change (EC)")
            ax.bar(x, tc_mean[order], bottom=ec_mean[order], color=secondary,
                    label="Technical change (TC)")
            ax.axhline(2.0, color="#0E4D64", linestyle="--", lw=1)
            ax.set_xticks(x)
            ax.set_xticklabels([names[i] for i in order],
                                rotation=45, ha="right", fontsize=opts["fontsize"] - 1)
            ax.set_xlabel(opts["xlabel"] or "DMU")
            ax.set_ylabel(opts["ylabel"] or "EC + TC (sum, 2.0 = neutral)")
            if not opts["title"]:
                ax.set_title("Mean EC + TC decomposition per DMU",
                              fontsize=opts["fontsize"] + 2, fontweight="bold")
            if opts["legend"]:
                ax.legend(fontsize=opts["fontsize"] - 1)
            return
        if self._result.slacks_input is None:
            ax.text(0.5, 0.5, "This model does not return slacks.",
                    ha="center", va="center", transform=ax.transAxes); return
        idx = int(np.nanargmin(np.asarray(self._result.efficiency, float)))
        sm = np.asarray(self._result.slacks_input[idx], float)
        sp = np.asarray(self._result.slacks_output[idx], float)
        in_names = self._result.input_names or [f"x{i+1}" for i in range(len(sm))]
        out_names = self._result.output_names or [f"y{r+1}" for r in range(len(sp))]
        name = (self._result.dmu_names or [f"DMU{i+1}" for i in range(self._result.n)])[idx]
        primary = opts["color"]; secondary = opts.get("color2", primary)
        width = 0.45
        pos_in  = np.arange(len(sm))
        pos_out = np.arange(len(sp)) + len(sm) + 1
        ax.bar(pos_in,  sm, width=width, color=primary,   label="input excess (s-)")
        ax.bar(pos_out, sp, width=width, color=secondary, label="output shortfall (s+)")
        ax.set_xticks(np.concatenate([pos_in, pos_out]))
        ax.set_xticklabels(list(in_names) + list(out_names),
                           rotation=45, ha="right", fontsize=opts["fontsize"] - 1)
        ax.set_ylabel(opts["ylabel"] or "Slack (absolute)")
        if not opts["title"]:
            ax.set_title(f"Slacks - {name}",
                         fontsize=opts["fontsize"] + 2, fontweight="bold")
        if opts["labels"]:
            for x, v in zip(pos_in, sm):
                if v > 0:
                    ax.text(x, v, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=opts["fontsize"] - 2)
            for x, v in zip(pos_out, sp):
                if v > 0:
                    ax.text(x, v, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=opts["fontsize"] - 2)
        if opts["legend"]: ax.legend(fontsize=opts["fontsize"] - 1)

    # ==================================================================
    # External data dialogs
    # ==================================================================
    def _fetch_eurostat_dialog(self):
        from ..sources.eurostat import fetch_eurostat
        code, ok = QInputDialog.getText(self, "Eurostat",
                                        "Dataset code (e.g. nama_10_gdp):")
        if not ok or not code: return
        flt, _ = QInputDialog.getText(self, "Filters",
                                      "Filter as k=v;k=v (optional):")
        filters = None
        if flt:
            filters = {}
            for kv in flt.split(";"):
                if "=" not in kv: continue
                k, v = kv.split("=", 1)
                filters[k.strip()] = v.strip().split(",") if "," in v else v.strip()
        try:
            df = fetch_eurostat(code, filters=filters)
        except Exception as e:
            QMessageBox.critical(self, "Eurostat error", str(e)); return
        self._set_data(df, source=f"eurostat:{code}",
                        role_hints={df.columns[0]: "DMU"})

    def _fetch_worldbank_dialog(self):
        from ..sources.worldbank import fetch_worldbank
        ind, ok = QInputDialog.getText(self, "World Bank",
                                       "Indicator (e.g. NY.GDP.PCAP.CD):")
        if not ok or not ind: return
        ctry, ok = QInputDialog.getText(self, "Countries",
                                        "ISO3 codes, ;-separated (e.g. SVN;DEU;FRA):")
        if not ok or not ctry: return
        try:
            df = fetch_worldbank(ind, ctry.split(";"))
        except Exception as e:
            QMessageBox.critical(self, "World Bank error", str(e)); return
        self._set_data(df, source=f"worldbank:{ind}",
                        role_hints={"country_code": "DMU"})


    # ==================================================================
    # Cat-8: GUI/UX additions
    # ==================================================================
    def _toggle_dark_mode(self, checked: bool):
        try:
            self._qsettings.setValue("ui/dark", checked)
        except Exception:
            pass
        self._apply_appearance()

    # ---- Appearance handlers --------------------------------------
    def _apply_appearance(self):
        """Read current appearance prefs from QSettings and apply globally."""
        from PySide6.QtWidgets import QApplication
        from PySide6.QtGui import QFont
        from .style import (build_stylesheet, PALETTES, DEFAULT_PALETTE,
                            DEFAULT_FONT_FAMILY, DEFAULT_FONT_SIZE)
        pal_name   = str(self._qsettings.value("ui/palette", DEFAULT_PALETTE, type=str))
        custom_hex = self._qsettings.value("ui/palette_custom", "", type=str)
        font_name  = str(self._qsettings.value("ui/font_family", DEFAULT_FONT_FAMILY, type=str))
        font_size  = int(self._qsettings.value("ui/font_size", DEFAULT_FONT_SIZE, type=int))
        is_dark    = bool(self._qsettings.value("ui/dark", False, type=bool))

        # Custom palette: build a one-off entry
        if pal_name == "_custom_" and custom_hex:
            pal_used = self._make_custom_palette(custom_hex)
            # temporarily inject into PALETTES so build_stylesheet finds it
            PALETTES["_custom_"] = pal_used
        elif pal_name not in PALETTES:
            pal_name = DEFAULT_PALETTE

        qss = build_stylesheet(palette_name=pal_name,
                                font_family=font_name,
                                font_size=font_size,
                                dark=is_dark)
        app = QApplication.instance()
        app.setStyleSheet(qss)
        app.setFont(QFont(font_name, font_size))

    def _make_custom_palette(self, hex_color: str) -> dict:
        """Derive a 5-shade palette from a single hex colour."""
        from PySide6.QtGui import QColor
        c = QColor(hex_color)
        if not c.isValid():
            from .style import PALETTES, DEFAULT_PALETTE
            return PALETTES[DEFAULT_PALETTE]
        h, s, v, _ = c.getHsv()
        def adj(dh=0, ds=0, dv=0):
            nh = max(0, min(359, h + dh))
            ns = max(0, min(255, s + ds))
            nv = max(0, min(255, v + dv))
            r = QColor.fromHsv(nh, ns, nv)
            return r.name()
        return {
            "accent":       c.name(),
            "accent_dark":  adj(dv=-40, ds=10),
            "accent_light": adj(dv=20,  ds=-15),
            "accent_hover": adj(dv=-20),
            "accent_soft":  adj(dv=255 - v, ds=-int(s * 0.85)),
            "accent_rgba":  f"{c.red()}, {c.green()}, {c.blue()}",
        }

    def _set_palette(self, name: str):
        self._qsettings.setValue("ui/palette", name)
        self._qsettings.setValue("ui/palette_custom", "")
        self._apply_appearance()

    def _pick_custom_accent(self):
        from PySide6.QtWidgets import QColorDialog
        from PySide6.QtGui import QColor
        from .style import PALETTES, DEFAULT_PALETTE
        cur = self._qsettings.value("ui/palette_custom", "", type=str) \
              or PALETTES.get(self._qsettings.value("ui/palette", DEFAULT_PALETTE, type=str),
                              PALETTES[DEFAULT_PALETTE])["accent"]
        col = QColorDialog.getColor(QColor(cur), self, "Choose accent colour")
        if not col.isValid():
            return
        self._qsettings.setValue("ui/palette", "_custom_")
        self._qsettings.setValue("ui/palette_custom", col.name())
        # uncheck the radio group items so the user sees that no preset is active
        for a in self._palette_group.actions():
            a.setChecked(False)
        self._apply_appearance()

    def _set_font_family(self, name: str):
        self._qsettings.setValue("ui/font_family", name)
        self._apply_appearance()

    def _set_font_size(self, size: int):
        self._qsettings.setValue("ui/font_size", int(size))
        self._apply_appearance()

    def _pick_font_dialog(self):
        from PySide6.QtWidgets import QFontDialog
        from PySide6.QtGui import QFont
        from .style import DEFAULT_FONT_FAMILY, DEFAULT_FONT_SIZE
        cur_family = str(self._qsettings.value("ui/font_family", DEFAULT_FONT_FAMILY, type=str))
        cur_size = int(self._qsettings.value("ui/font_size", DEFAULT_FONT_SIZE, type=int))
        font, ok = QFontDialog.getFont(QFont(cur_family, cur_size), self, "Choose font")
        if not ok:
            return
        self._qsettings.setValue("ui/font_family", font.family())
        self._qsettings.setValue("ui/font_size", font.pointSize())
        self._apply_appearance()

    def _reset_appearance(self):
        from .style import DEFAULT_PALETTE, DEFAULT_FONT_FAMILY, DEFAULT_FONT_SIZE
        self._qsettings.setValue("ui/palette", DEFAULT_PALETTE)
        self._qsettings.setValue("ui/palette_custom", "")
        self._qsettings.setValue("ui/font_family", DEFAULT_FONT_FAMILY)
        self._qsettings.setValue("ui/font_size", DEFAULT_FONT_SIZE)
        self._qsettings.setValue("ui/dark", False)
        # Re-check the right radio buttons
        for a in self._palette_group.actions():
            a.setChecked(a.text() == DEFAULT_PALETTE)
        for a in self._font_group.actions():
            a.setChecked(a.text() == DEFAULT_FONT_FAMILY)
        for a in self._size_group.actions():
            a.setChecked(a.text() == f"{DEFAULT_FONT_SIZE} pt")
        self.act_dark.setChecked(False)
        self._apply_appearance()

    def _add_recent(self, path: str):
        try:
            recent = list(self._qsettings.value("io/recent", [], type=list))
        except Exception:
            recent = []
        if not isinstance(recent, list):
            recent = []
        if path in recent:
            recent.remove(path)
        recent.insert(0, path)
        recent = recent[:8]
        self._qsettings.setValue("io/recent", recent)

    def _refresh_recent_menu(self):
        self.menu_recent.clear()
        try:
            recent = list(self._qsettings.value("io/recent", [], type=list))
        except Exception:
            recent = []
        if not isinstance(recent, list) or not recent:
            act = QAction("(no recent files)", self); act.setEnabled(False)
            self.menu_recent.addAction(act); return
        for p in recent:
            act = QAction(p, self)
            act.triggered.connect(lambda _=False, pp=p: self._open_recent(pp))
            self.menu_recent.addAction(act)
        self.menu_recent.addSeparator()
        clear = QAction("Clear list", self)
        clear.triggered.connect(lambda: self._qsettings.setValue("io/recent", []))
        self.menu_recent.addAction(clear)

    def _open_recent(self, path: str):
        from pathlib import Path
        if not Path(path).exists():
            QMessageBox.warning(self, "Recent files",
                                  f"File no longer exists:\n{path}")
            return
        ext = path.lower().rsplit(".", 1)[-1]
        try:
            if ext in ("pydeax-project", "zip"):
                self._load_project_from(path); return
            if ext in ("xls", "xlsx"):
                df = pd.read_excel(path)
            elif ext == "tsv":
                df = pd.read_csv(path, sep="\t")
            elif ext == "dta":
                from ..io import read_stata; df = read_stata(path)
            elif ext == "sas7bdat":
                from ..io import read_sas; df = read_sas(path)
            elif ext == "sav":
                from ..io import read_spss; df = read_spss(path)
            else:
                df = pd.read_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Open recent failed", str(e)); return
        self._set_data(df, source=Path(path).name)
        self._add_recent(path)

    def _save_project(self):
        if self._df is None or self._df.empty:
            QMessageBox.information(self, "Save project",
                "Load a dataset first."); return
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Save project", "project.pydeax-project",
            "pydeax project (*.pydeax-project);;ZIP (*.zip)")
        if not path: return
        import zipfile, json, io as pyio
        roles = self.roles.roles()
        manifest = {
            "version": 1,
            "model_code": self._current_model_code(),
            "orientation": self.cb_orient.currentText(),
        }
        if self._df is not None:
            csv_buf = pyio.StringIO()
            self._df.to_csv(csv_buf, index=False)
            csv_data = csv_buf.getvalue()
        else:
            csv_data = ""
        try:
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("manifest.json", json.dumps(manifest, indent=2))
                zf.writestr("data.csv", csv_data)
            self._add_recent(path)
            self.statusBar().showMessage(f"Saved project: {path}", 4000)
        except Exception as e:
            QMessageBox.critical(self, "Save project", str(e))


    def _open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open pydeax project", "",
            "pydeax project (*.pydeax-project);;ZIP (*.zip);;All files (*)")
        if not path:
            return
            return
        self._load_project_from(path)

    def _load_project_from(self, path):
        import zipfile, json, io as pyio
        try:
            with zipfile.ZipFile(path, "r") as zf:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                csv_data = zf.read("data.csv").decode("utf-8")
        except Exception as e:
            QMessageBox.critical(self, "Open project",
                                  f"Could not read project: {e}")
            return
        if csv_data.strip():
            df = pd.read_csv(pyio.StringIO(csv_data))
            self._set_data(df, source=Path(path).name)
        roles = manifest.get("roles", {})
        if roles and hasattr(self.roles, "set_roles"):
            try:
                self.roles.set_roles(roles)
            except Exception:
                pass
        code = manifest.get("model_code")
        if code:
            for i in range(self.cb_model.count()):
                if self.cb_model.itemData(i) == code:
                    self.cb_model.setCurrentIndex(i)
                    break
        orient = manifest.get("orientation")
        if orient:
            idx = self.cb_orient.findText(orient)
            if idx >= 0:
                self.cb_orient.setCurrentIndex(idx)
        self._add_recent(path)
        self.statusBar().showMessage(f"Opened project: {path}", 4000)


def main():
    """Entry point for the pydeax desktop application."""
    import sys, traceback
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication(sys.argv)
    app.setApplicationName("pydeax")
    app.setOrganizationName("pydeax")
    app.setStyleSheet(get_stylesheet(False))
    try:
        win = MainWindow()
        try:
            win._apply_appearance()
        except Exception:
            pass
        win.show()
    except Exception as e:
        QMessageBox.critical(None, "pydeax startup failed",
                              f"{e}\n\n{traceback.format_exc()}")
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
