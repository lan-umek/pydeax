"""Helper that adds a 'Save as CSV/XLSX' right-click menu to any QTableView."""

from __future__ import annotations
from typing import Callable, Optional
import pandas as pd

from PySide6.QtCore import Qt, QPoint
from PySide6.QtGui import QAction, QCursor, QGuiApplication
from PySide6.QtWidgets import QTableView, QMenu, QFileDialog, QMessageBox


def attach_table_export(table: QTableView,
                         get_df: Callable[[], pd.DataFrame],
                         default_name: str = "table") -> None:
    """Wire up a right-click context menu on `table` with:
        * Save as CSV...
        * Save as Excel (.xlsx)...
        * Copy to clipboard (TSV, paste-able into Excel)
    `get_df` is called when the user clicks save and must return the DataFrame
    currently displayed (or any custom DataFrame to export).
    """
    table.setContextMenuPolicy(Qt.CustomContextMenu)

    def _show_menu(pos: QPoint):
        menu = QMenu(table)
        a_csv = QAction("Save as CSV...", table)
        a_csv.triggered.connect(lambda: _save(get_df, default_name, "csv"))
        menu.addAction(a_csv)
        a_xlsx = QAction("Save as Excel (.xlsx)...", table)
        a_xlsx.triggered.connect(lambda: _save(get_df, default_name, "xlsx"))
        menu.addAction(a_xlsx)
        menu.addSeparator()
        a_clip = QAction("Copy to clipboard (TSV)", table)
        a_clip.triggered.connect(lambda: _copy_clipboard(get_df))
        menu.addAction(a_clip)
        menu.addSeparator()
        a_ai = QAction("AI describe...", table)
        a_ai.triggered.connect(lambda: _ai_describe_table(get_df, default_name, table))
        menu.addAction(a_ai)
        menu.exec(table.viewport().mapToGlobal(pos))


def _ai_describe_table(get_df, name, parent):
    df = get_df()
    if df is None or df.empty:
        return
    try:
        from .ai_dialog import load_settings, AIDescribeDialog
        from ...ai import describe_table, DEFAULT_PROMPTS
    except ImportError as e:
        QMessageBox.warning(parent, "AI describe", f"AI module unavailable: {e}")
        return
    settings = load_settings()
    if not settings.api_key:
        QMessageBox.warning(parent, "AI describe",
                              "No API key set. Open File -> AI Settings to configure.")
        return
    default_prompt = DEFAULT_PROMPTS["table"].format(
        context=f"This is the '{name}' table from a DEA analysis.",
        table=df.head(50).to_string(max_cols=20, max_colwidth=30))
    def runner(prompt):
        # Use a custom prompt template that ignores the format placeholders
        from ...ai import chat_complete
        return chat_complete(prompt, settings=settings)
    dlg = AIDescribeDialog(default_prompt, runner, parent=parent,
                             title=f"AI describe - {name}")
    dlg.exec()

    table.customContextMenuRequested.connect(_show_menu)


def _save(get_df: Callable[[], pd.DataFrame], default_name: str, ext: str) -> None:
    df = get_df()
    if df is None or df.empty:
        return
    if ext == "csv":
        path, _ = QFileDialog.getSaveFileName(None, "Save CSV",
                                                f"{default_name}.csv", "CSV (*.csv)")
        if not path: return
        try:
            df.to_csv(path, index=True)
        except Exception as e:
            QMessageBox.critical(None, "Save failed", str(e))
            return
    elif ext == "xlsx":
        path, _ = QFileDialog.getSaveFileName(None, "Save Excel",
                                                f"{default_name}.xlsx", "Excel (*.xlsx)")
        if not path: return
        try:
            df.to_excel(path)
        except ImportError as e:
            QMessageBox.warning(
                None, "Excel export not available",
                "Install openpyxl:\n    python -m pip install openpyxl\n\n"
                f"Original error: {e}")
            return
        except Exception as e:
            QMessageBox.critical(None, "Save failed", str(e))
            return


def _copy_clipboard(get_df: Callable[[], pd.DataFrame]) -> None:
    df = get_df()
    if df is None or df.empty:
        return
    try:
        text = df.to_csv(sep="\t", index=True)
        QGuiApplication.clipboard().setText(text)
    except Exception as e:
        QMessageBox.critical(None, "Copy failed", str(e))
