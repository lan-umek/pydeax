"""Interactive Report tab - section toggles + Word/PDF/MD/LaTeX/XLSX export."""

from __future__ import annotations
from pathlib import Path
from typing import Optional, List
import io
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QLabel,
    QLineEdit, QComboBox, QCheckBox, QPushButton, QFrame, QFileDialog,
    QMessageBox, QTextEdit, QSpinBox, QGroupBox,
)

from ...report import generate_report


_FORMATS = [
    ("Word (.docx)",                       "docx"),
    ("PDF (.pdf)",                         "pdf"),
    ("HTML interactive (.html)",           "html"),
    ("PowerPoint (.pptx)",                 "pptx"),
    ("Markdown (.md)",                     "md"),
    ("Markdown - GitHub flavoured (.md)",  "md_github"),
    ("LaTeX (.tex)",                       "tex"),
    ("LaTeX paper-ready (booktabs) (.tex)","tex_paper"),
    ("Excel (.xlsx)",                      "xlsx"),
]


class ReportTab(QWidget):
    """Interactive report builder - tick which sections to include and pick a format."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._result = None
        self._df: Optional[pd.DataFrame] = None
        self._dataset_name = ""
        self._extras_provider = None  # optional callable that returns dict of extras
        self._charts_provider = None  # callable that returns list of figures
        self._ai_provider = None      # callable returning list of AI entries
        self._build()

    def set_ai_provider(self, fn):
        """Optional: a callable returning ticked AI output entries (dicts)
        from the AIOutputsTab. Each entry has 'title' and 'response' keys."""
        self._ai_provider = fn

    def set_data(self, result, df, dataset_name: str = ""):
        self._result = result
        self._df = df
        self._dataset_name = dataset_name
        if result is not None:
            self.lbl_state.setText(
                f"<b>Ready.</b>  Model: <b>{result.model}</b> &middot; "
                f"DMUs: <b>{result.n}</b> &middot; "
                f"dataset: <b>{dataset_name or '(custom)'}</b>")
            self.btn_generate.setEnabled(True)
            self.btn_md.setEnabled(True)
        else:
            self.lbl_state.setText("Run a DEA model first.")
            self.btn_generate.setEnabled(False)
            self.btn_md.setEnabled(False)

    def set_chart_provider(self, fn):
        """Optional: a callable returning list of matplotlib Figures to embed
        in xlsx and docx outputs."""
        self._charts_provider = fn

    # ---------------------------------------------------------- UI
    def _build(self):
        outer = QVBoxLayout(self); outer.setSpacing(10)

        # Intro card
        intro = QFrame(); intro.setProperty("card", True)
        il = QVBoxLayout(intro); il.setContentsMargins(14, 12, 14, 12); il.setSpacing(4)
        ttl = QLabel("Auto-generated DEA report"); ttl.setProperty("role", "card-title")
        il.addWidget(ttl)
        hint = QLabel(
            "Tick the sections you want, choose a format and click "
            "<b>Generate report</b>.  All formats are produced from the same "
            "single source so the content is identical across them.")
        hint.setProperty("role", "hint"); hint.setWordWrap(True)
        il.addWidget(hint)
        self.lbl_state = QLabel("Run a DEA model first.")
        self.lbl_state.setProperty("role", "subtitle")
        il.addWidget(self.lbl_state)
        outer.addWidget(intro)

        # Two columns: left = section toggles + counts, right = format + meta
        body = QHBoxLayout(); body.setSpacing(10)

        # ----- Sections card
        sec_card = QGroupBox("Sections to include")
        sl = QVBoxLayout(sec_card); sl.setContentsMargins(12, 16, 12, 12); sl.setSpacing(6)
        self.ck_summary     = QCheckBox("Summary (KPIs)"); self.ck_summary.setChecked(True)
        self.ck_methodology = QCheckBox("Methodology"); self.ck_methodology.setChecked(True)
        self.ck_top         = QCheckBox("Top performers")
        self.ck_top.setChecked(True)
        self.ck_bottom      = QCheckBox("Bottom performers")
        self.ck_bottom.setChecked(True)
        self.ck_peers       = QCheckBox("Reference set / peers")
        self.ck_peers.setChecked(True)
        self.ck_extras      = QCheckBox("Custom extras (if provided)")
        self.ck_refs        = QCheckBox("References (DEA literature)")
        self.ck_refs.setChecked(True)
        self.ck_charts      = QCheckBox("Embed charts (only DOCX / XLSX)")
        self.ck_ai          = QCheckBox("Include AI outputs (from AI tab)")
        self.ck_ai.setChecked(True)
        self.ck_ai.setToolTip(
            "Inserts each ticked entry from the AI outputs tab as a "
            "section in the generated report.")
        for ck in (self.ck_summary, self.ck_methodology, self.ck_top, self.ck_bottom,
                   self.ck_peers, self.ck_extras, self.ck_refs, self.ck_charts,
                   self.ck_ai):
            sl.addWidget(ck)

        # Counts row
        rowf = QFormLayout()
        self.sb_top = QSpinBox(); self.sb_top.setRange(1, 1000); self.sb_top.setValue(10)
        self.sb_bot = QSpinBox(); self.sb_bot.setRange(1, 1000); self.sb_bot.setValue(10)
        rowf.addRow("Top N:", self.sb_top)
        rowf.addRow("Bottom N:", self.sb_bot)
        sl.addLayout(rowf)
        sl.addStretch(1)
        body.addWidget(sec_card, 1)

        # ----- Meta + format card
        meta_card = QGroupBox("Output")
        mf = QFormLayout(meta_card); mf.setContentsMargins(12, 16, 12, 12); mf.setSpacing(8)
        self.ed_title = QLineEdit("DEA analysis report")
        mf.addRow("Title:", self.ed_title)
        self.ed_dataset = QLineEdit("")
        self.ed_dataset.setPlaceholderText("(optional, e.g. countries_eu)")
        mf.addRow("Dataset name:", self.ed_dataset)
        self.cb_format = QComboBox()
        for label, _ in _FORMATS:
            self.cb_format.addItem(label)
        mf.addRow("Format:", self.cb_format)

        self.btn_generate = QPushButton("Generate report and save to file...")
        self.btn_generate.clicked.connect(self._generate_main)
        self.btn_generate.setEnabled(False)
        mf.addRow(self.btn_generate)

        self.btn_md = QPushButton("Quick Markdown preview")
        self.btn_md.setProperty("secondary", True)
        self.btn_md.clicked.connect(self._preview_md)
        self.btn_md.setEnabled(False)
        mf.addRow(self.btn_md)

        body.addWidget(meta_card, 1)
        outer.addLayout(body, 0)

        # ----- Preview card
        prev_card = QFrame(); prev_card.setProperty("card", True)
        pl = QVBoxLayout(prev_card); pl.setContentsMargins(12, 12, 12, 12)
        pl.addWidget(QLabel("<b>Preview</b>"))
        self.txt_preview = QTextEdit(); self.txt_preview.setReadOnly(True)
        self.txt_preview.setMinimumHeight(220)
        self.txt_preview.setStyleSheet(
            "QTextEdit{font-family:Consolas, 'Courier New', monospace;"
            "font-size:9pt;background:#FAFCFD;}")
        pl.addWidget(self.txt_preview, 1)
        outer.addWidget(prev_card, 1)

    # ---------------------------------------------------------- actions
    def _selected_sections(self) -> List[str]:
        s = []
        if self.ck_summary.isChecked():     s.append("summary")
        if self.ck_methodology.isChecked(): s.append("methodology")
        if self.ck_top.isChecked():         s.append("top")
        if self.ck_bottom.isChecked():      s.append("bottom")
        if self.ck_peers.isChecked():       s.append("peers")
        if self.ck_extras.isChecked():      s.append("extras")
        if self.ck_refs.isChecked():        s.append("references")
        return s

    def _collect_charts(self):
        if not self.ck_charts.isChecked() or self._charts_provider is None:
            return None
        try:
            charts = self._charts_provider()
            return list(charts) if charts else None
        except Exception:
            return None

    def _generate_main(self):
        if self._result is None:
            QMessageBox.warning(self, "No result", "Run a DEA model first.")
            return
        kind = self.cb_format.currentText()
        ext = dict(_FORMATS)[kind]
        flt = {"docx":      "Word (*.docx)",
                "pdf":       "PDF (*.pdf)",
                "html":      "HTML (*.html)",
                "pptx":      "PowerPoint (*.pptx)",
                "md":        "Markdown (*.md)",
                "md_github": "Markdown (*.md)",
                "tex":       "LaTeX (*.tex)",
                "tex_paper": "LaTeX (*.tex)",
                "xlsx":      "Excel (*.xlsx)"}.get(ext, "All (*.*)")
        # Map fmt name to actual file extension on disk
        disk_ext = {"md_github": "md", "tex_paper": "tex"}.get(ext, ext)
        path, _ = QFileDialog.getSaveFileName(self, "Save report",
                                              f"dea_report.{disk_ext}", flt)
        if not path:
            return
        # Build extras: combine any existing extras_provider with the
        # ticked AI outputs (if the user wants them included).
        extras = {}
        if self._extras_provider:
            try:
                extras.update(self._extras_provider() or {})
            except Exception:
                pass
        if self.ck_ai.isChecked() and self._ai_provider:
            try:
                ai_entries = self._ai_provider() or []
                for e in ai_entries:
                    title = e.get("title", "AI output")
                    body = e.get("response", "").strip()
                    if not body:
                        continue
                    # Avoid duplicate keys: append timestamp if title already present
                    key = f"AI: {title}"
                    if key in extras:
                        key = f"{key} ({e.get('timestamp', '')})"
                    extras[key] = body
            except Exception:
                pass

        # Make sure 'extras' is in selected sections if we have any
        sections = self._selected_sections()
        if extras and "extras" not in sections:
            sections.append("extras")

        try:
            out = generate_report(
                self._result, out_path=path, fmt=ext,
                title=self.ed_title.text() or "DEA analysis report",
                dataset_name=(self.ed_dataset.text() or self._dataset_name or ""),
                sections=sections,
                n_top=self.sb_top.value(),
                n_bottom=self.sb_bot.value(),
                extras=extras or None,
                charts=self._collect_charts(),
            )
        except Exception as e:
            QMessageBox.critical(self, "Report failed", str(e))
            return
        self.txt_preview.setPlainText(
            f"Report written to:\n{out}\n\n"
            f"Format: {kind}\n"
            f"Sections: {', '.join(sections)}\n"
            f"Extras: {len(extras)} entr{'y' if len(extras) == 1 else 'ies'}")
        QMessageBox.information(self, "Report saved",
                                f"Report saved to:\n{out}")

    def _preview_md(self):
        """Generate a quick Markdown preview of the report into the
        preview pane (does not write any file)."""
        if self._result is None:
            QMessageBox.warning(self, "No result", "Run a DEA model first.")
            return
        # Build extras the same way as the main generator (so the user
        # sees what the report will actually look like).
        extras = {}
        if self._extras_provider:
            try:
                extras.update(self._extras_provider() or {})
            except Exception:
                pass
        if self.ck_ai.isChecked() and self._ai_provider:
            try:
                ai_entries = self._ai_provider() or []
                for e in ai_entries:
                    title = e.get("title", "AI output")
                    body = e.get("response", "").strip()
                    if not body:
                        continue
                    key = f"AI: {title}"
                    if key in extras:
                        key = f"{key} ({e.get('timestamp', '')})"
                    extras[key] = body
            except Exception:
                pass
        sections = self._selected_sections()
        if extras and "extras" not in sections:
            sections.append("extras")
        # Write to a temp file then read it back as text.
        import tempfile, os
        fd, tmp = tempfile.mkstemp(suffix=".md", prefix="pydeax_preview_")
        os.close(fd)
        try:
            generate_report(
                self._result, out_path=tmp, fmt="md",
                title=self.ed_title.text() or "DEA analysis report",
                dataset_name=(self.ed_dataset.text() or self._dataset_name or ""),
                sections=sections,
                n_top=self.sb_top.value(),
                n_bottom=self.sb_bot.value(),
                extras=extras or None,
                charts=None,
            )
            with open(tmp, "r", encoding="utf-8") as f:
                self.txt_preview.setPlainText(f.read())
        except Exception as e:
            QMessageBox.critical(self, "Preview failed", str(e))
        finally:
            try:
                os.unlink(tmp)
            except Exception:
                pass
