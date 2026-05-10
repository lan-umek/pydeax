"""AI Outputs tab — collects every AI-generated text in one place.

Every time the user invokes one of the File -> AI ... menu actions, the
result is logged here as a new entry with a timestamp, title, source
prompt (if available) and full response. The user can:

* Browse / edit / delete entries.
* Tick "Include in report" for the entries they want carried into the
  final auto-generated report (the Report tab queries this widget).
* Copy any entry to the clipboard or export everything to a markdown file.

The tab is positioned BEFORE the Report tab so the workflow is
"generate AI insights → curate → include in report".
"""
from __future__ import annotations
from datetime import datetime
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QListWidget,
    QListWidgetItem, QFrame, QTextEdit, QSplitter, QMessageBox,
    QFileDialog, QCheckBox,
)


class AIOutputsTab(QWidget):
    """Persistent log of AI-generated outputs across the session."""

    contentsChanged = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._entries: List[Dict] = []   # each: title, ts, prompt, response, include
        self._build()

    # ---------------------------------------------------------------- API
    def add_entry(self, title: str, response: str, *,
                    prompt: str = "", source: str = ""):
        """Log a new AI output. Called by MainWindow whenever an AI action
        produces text (suggest model, describe dataset, explain DMU, ...).
        """
        entry = {
            "title":    title,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source":    source,
            "prompt":    prompt or "",
            "response":  response,
            "include":   True,    # default: include in report
        }
        self._entries.append(entry)
        self._refresh_list()
        # Auto-select the new entry
        self.lst.setCurrentRow(len(self._entries) - 1)
        self.contentsChanged.emit()

    def get_included_entries(self) -> List[Dict]:
        """Entries the user has ticked for inclusion in the report."""
        return [e for e in self._entries if e.get("include", True)]

    def all_entries(self) -> List[Dict]:
        return list(self._entries)

    def clear_all(self):
        self._entries = []
        self._refresh_list()
        self.txt_view.clear()
        self.contentsChanged.emit()

    # ---------------------------------------------------------------- UI
    def _build(self):
        outer = QVBoxLayout(self); outer.setSpacing(8)
        intro = QFrame(); intro.setProperty("card", True)
        il = QVBoxLayout(intro); il.setContentsMargins(14, 12, 14, 12)
        ttl = QLabel("AI outputs"); ttl.setProperty("role", "card-title")
        il.addWidget(ttl)
        hint = QLabel(
            "Every result from <b>File → AI ...</b> is logged here. "
            "Tick the entries you want carried into the auto-generated "
            "report on the next tab. You can edit text in place — your "
            "edits are what end up in the report.")
        hint.setProperty("role", "hint"); hint.setWordWrap(True)
        il.addWidget(hint)
        outer.addWidget(intro)

        split = QSplitter(Qt.Horizontal)
        # ---- left: list of entries ----
        left = QFrame(); left.setProperty("card", True)
        ll = QVBoxLayout(left); ll.setContentsMargins(10, 10, 10, 10)
        ll.addWidget(QLabel("<b>Generated outputs</b>"))
        self.lst = QListWidget()
        self.lst.currentRowChanged.connect(self._on_select)
        self.lst.itemChanged.connect(self._on_item_changed)
        ll.addWidget(self.lst, 1)
        bbar = QHBoxLayout()
        self.btn_del = QPushButton("Delete"); self.btn_del.clicked.connect(self._delete)
        self.btn_clear = QPushButton("Clear all"); self.btn_clear.clicked.connect(self._confirm_clear)
        self.btn_export = QPushButton("Export all to markdown...")
        self.btn_export.clicked.connect(self._export_md)
        bbar.addWidget(self.btn_del); bbar.addWidget(self.btn_clear)
        bbar.addStretch(1); bbar.addWidget(self.btn_export)
        ll.addLayout(bbar)
        split.addWidget(left)

        # ---- right: text view ----
        right = QFrame(); right.setProperty("card", True)
        rl = QVBoxLayout(right); rl.setContentsMargins(10, 10, 10, 10)
        self.lbl_meta = QLabel("(select an entry on the left)")
        self.lbl_meta.setProperty("role", "subtitle")
        rl.addWidget(self.lbl_meta)
        self.txt_view = QTextEdit()
        self.txt_view.setPlaceholderText(
            "AI-generated text will appear here. You can edit it freely; "
            "edits propagate to the report.")
        self.txt_view.textChanged.connect(self._on_text_edited)
        rl.addWidget(self.txt_view, 1)
        bottom = QHBoxLayout()
        self.btn_copy = QPushButton("Copy to clipboard")
        self.btn_copy.clicked.connect(self._copy)
        bottom.addWidget(self.btn_copy)
        bottom.addStretch(1)
        rl.addLayout(bottom)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 2)
        outer.addWidget(split, 1)

    # ---------------------------------------------------------- internals
    def _refresh_list(self):
        self.lst.blockSignals(True)
        self.lst.clear()
        for e in self._entries:
            it = QListWidgetItem(f"[{e['timestamp']}]  {e['title']}")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if e.get("include", True) else Qt.Unchecked)
            it.setToolTip("Tick to include this entry in the auto-generated "
                            "report on the Report tab.")
            self.lst.addItem(it)
        self.lst.blockSignals(False)

    def _on_select(self, row: int):
        if row < 0 or row >= len(self._entries):
            self.txt_view.clear()
            self.lbl_meta.setText("(select an entry on the left)")
            return
        e = self._entries[row]
        self.lbl_meta.setText(f"<b>{e['title']}</b>  &middot;  {e['timestamp']}"
                                + (f"  &middot;  source: {e['source']}"
                                    if e.get('source') else ""))
        self.txt_view.blockSignals(True)
        self.txt_view.setPlainText(e["response"])
        self.txt_view.blockSignals(False)

    def _on_item_changed(self, item: QListWidgetItem):
        row = self.lst.row(item)
        if 0 <= row < len(self._entries):
            self._entries[row]["include"] = (item.checkState() == Qt.Checked)
            self.contentsChanged.emit()

    def _on_text_edited(self):
        row = self.lst.currentRow()
        if 0 <= row < len(self._entries):
            self._entries[row]["response"] = self.txt_view.toPlainText()
            self.contentsChanged.emit()

    def _delete(self):
        row = self.lst.currentRow()
        if row < 0 or row >= len(self._entries):
            return
        del self._entries[row]
        self._refresh_list()
        self.txt_view.clear()
        self.lbl_meta.setText("(select an entry on the left)")
        self.contentsChanged.emit()

    def _confirm_clear(self):
        if not self._entries:
            return
        ans = QMessageBox.question(
            self, "Clear all AI outputs?",
            f"Remove all {len(self._entries)} entries? This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans == QMessageBox.Yes:
            self.clear_all()

    def _copy(self):
        QGuiApplication.clipboard().setText(self.txt_view.toPlainText())

    def _export_md(self):
        if not self._entries:
            QMessageBox.information(self, "Nothing to export",
                                      "No AI outputs yet."); return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export AI outputs to Markdown", "ai_outputs.md",
            "Markdown (*.md);;All (*.*)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# AI outputs — pydeax session\n\n")
                f.write(f"Exported: {datetime.now().isoformat(timespec='seconds')}\n\n")
                for i, e in enumerate(self._entries, 1):
                    mark = "(included)" if e.get("include", True) else "(excluded)"
                    f.write(f"## {i}. {e['title']} {mark}\n\n")
                    f.write(f"*{e['timestamp']}*"
                            + (f"  ·  source: {e['source']}\n\n"
                                if e.get('source') else "\n\n"))
                    f.write(e['response'].rstrip() + "\n\n---\n\n")
            QMessageBox.information(self, "Exported",
                                      f"Wrote {len(self._entries)} entries to:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
