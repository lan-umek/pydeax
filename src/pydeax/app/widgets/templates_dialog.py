"""GUI dialog for browsing and applying domain-specific DEA templates."""
from __future__ import annotations
from typing import Optional
import pandas as pd

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QLabel, QPushButton, QDialogButtonBox, QFrame, QTextBrowser,
    QGroupBox, QFormLayout, QSplitter,
)

from ...templates import ALL_TEMPLATES, get_template, IndustryTemplate


class TemplatesDialog(QDialog):
    """Browse industry templates and apply one to the current session.

    Emits ``apply_template`` with the chosen :class:`IndustryTemplate`.
    The main window then loads the sample dataset, sets the roles, and
    selects the suggested model.
    """

    apply_template = Signal(object)   # IndustryTemplate

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Industry templates")
        self.resize(880, 580)
        self._build()

    def _build(self):
        outer = QVBoxLayout(self); outer.setSpacing(8)
        outer.addWidget(QLabel(
            "<b>Industry-specific DEA templates</b> &mdash; pre-defined "
            "input/output schemas, recommended models and citable "
            "references for common application domains."))

        splitter = QSplitter(Qt.Horizontal)
        # Left: template list
        self.lst = QListWidget()
        for name, t in ALL_TEMPLATES.items():
            item = QListWidgetItem(f"{t.title}\n  ({t.domain})")
            item.setData(Qt.UserRole, name)
            self.lst.addItem(item)
        self.lst.currentItemChanged.connect(self._on_select)
        splitter.addWidget(self.lst)

        # Right: details
        right = QFrame(); right.setProperty("card", True)
        rl = QVBoxLayout(right); rl.setContentsMargins(12, 12, 12, 12)
        self.lbl_title = QLabel("<b>Select a template</b>")
        self.lbl_title.setProperty("role", "card-title")
        rl.addWidget(self.lbl_title)
        self.txt_desc = QTextBrowser(); self.txt_desc.setOpenExternalLinks(True)
        rl.addWidget(self.txt_desc, 1)
        splitter.addWidget(right)
        splitter.setSizes([260, 600])
        outer.addWidget(splitter, 1)

        # Bottom buttons
        bb = QDialogButtonBox(QDialogButtonBox.Apply | QDialogButtonBox.Close)
        bb.button(QDialogButtonBox.Apply).setText("Load template")
        bb.button(QDialogButtonBox.Apply).clicked.connect(self._on_apply)
        bb.button(QDialogButtonBox.Close).clicked.connect(self.reject)
        outer.addWidget(bb)

        # Select first template
        if self.lst.count() > 0:
            self.lst.setCurrentRow(0)

    def _on_select(self, item, _prev=None):
        if item is None: return
        name = item.data(Qt.UserRole)
        t: IndustryTemplate = get_template(name)
        self.lbl_title.setText(f"<b>{t.title}</b>")
        html = []
        html.append(f"<p><i>{t.description}</i></p>")
        html.append(f"<p><b>Domain:</b> {t.domain} &middot; "
                     f"<b>Sample dataset:</b> "
                     f"<code>{t.sample_dataset}</code></p>")
        html.append(f"<p><b>Suggested setup:</b><br>"
                     f"&nbsp;&nbsp;model = <code>{t.suggested_model}</code><br>"
                     f"&nbsp;&nbsp;orientation = <code>{t.suggested_orientation}</code><br>"
                     f"&nbsp;&nbsp;rts = <code>{t.suggested_rts}</code></p>")
        html.append("<p><b>Inputs:</b><br>" +
                     "<br>".join(f"&nbsp;&nbsp;&middot; <code>{c}</code>"
                                  for c in t.inputs) + "</p>")
        html.append("<p><b>Outputs:</b><br>" +
                     "<br>".join(f"&nbsp;&nbsp;&middot; <code>{c}</code>"
                                  for c in t.outputs) + "</p>")
        if t.intermediates:
            html.append("<p><b>Intermediates:</b><br>" +
                         "<br>".join(f"&nbsp;&nbsp;&middot; <code>{c}</code>"
                                      for c in t.intermediates) + "</p>")
        if t.notes:
            html.append(f"<p><b>Notes:</b><br>{t.notes}</p>")
        html.append(f"<p style='color:#5B6776;font-size:9pt'>"
                     f"<b>Reference:</b> {t.reference}</p>")
        self.txt_desc.setHtml("".join(html))

    def _on_apply(self):
        item = self.lst.currentItem()
        if item is None: return
        name = item.data(Qt.UserRole)
        t = get_template(name)
        self.apply_template.emit(t)
        self.accept()


__all__ = ["TemplatesDialog"]
