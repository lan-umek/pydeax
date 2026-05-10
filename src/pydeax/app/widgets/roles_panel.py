"""
Roles panel - assignment of variables to DEA roles.

Each role box has a small [+] and [-] button in its header:

    [+]  takes whichever variables are SELECTED in Available and adds them
         to this role.
    [-]  takes whichever variables are SELECTED in this role's list and
         sends them back to Available.

You can also drag & drop, right-click for "Move to..." menu, or
double-click in Available to move into the focused role.
"""

from __future__ import annotations
from typing import Dict, List, Optional
import pandas as pd

from PySide6.QtCore import Qt, Signal, QPoint, QSize
from PySide6.QtGui import QFont, QAction, QCursor, QIcon
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QFrame, QSizePolicy, QToolButton,
    QAbstractItemView, QMenu,
)


ROLES = ["DMU", "Inputs", "Outputs", "Intermediates",
         "Undesirable", "Non-discretionary", "Time"]

ROLE_COLOR = {
    "DMU":               "#0E4D64",
    "Inputs":            "#2E933C",
    "Outputs":           "#1A6E8E",
    "Intermediates":     "#E0A458",
    "Undesirable":       "#C44536",
    "Non-discretionary": "#6C757D",
    "Time":              "#7B5EA7",
}

NUMERIC_KIND = "biufc"
AVAILABLE = "Available"


def _make_item(name: str, dtype_kind: str = "O") -> QListWidgetItem:
    it = QListWidgetItem(name)
    if dtype_kind in NUMERIC_KIND:
        it.setData(Qt.UserRole, "numeric")
        it.setToolTip(f"Numeric column: {name}")
    else:
        it.setData(Qt.UserRole, "text")
        it.setToolTip(f"Text/category column: {name}")
        f = it.font(); f.setItalic(True); it.setFont(f)
    return it


class _RoleListWidget(QListWidget):
    """QListWidget with reliable cross-list MOVE semantics."""

    itemsMoved = Signal()

    def __init__(self, role: str, parent: Optional[QWidget] = None,
                 single_item: bool = False):
        super().__init__(parent)
        self._role = role
        self._single = single_item
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

    @property
    def role(self) -> str:
        return self._role

    def _all_lists(self):
        # walk up to the top-level RolesPanel and collect all role lists
        top = self
        while top.parentWidget() is not None:
            top = top.parentWidget()
        return top.findChildren(_RoleListWidget)

    def _find_list(self, role: str):
        for lst in self._all_lists():
            if lst.role == role:
                return lst
        return None

    def dropEvent(self, event):
        src = event.source()
        if isinstance(src, _RoleListWidget) and src is not self:
            items = src.selectedItems()
            for it in items:
                src.takeItem(src.row(it))
            for it in items:
                self.addItem(it)
            if self._single and self.count() > 1:
                avail = self._find_list(AVAILABLE)
                if avail is not None:
                    while self.count() > 1:
                        avail.addItem(self.takeItem(0))
            event.acceptProposedAction()
            self.itemsMoved.emit()
            src.itemsMoved.emit()
        else:
            super().dropEvent(event)
            self.itemsMoved.emit()

    def _show_context_menu(self, pos: QPoint):
        items = self.selectedItems()
        if not items:
            it = self.itemAt(pos)
            if it is not None:
                items = [it]
                it.setSelected(True)
        if not items:
            return
        menu = QMenu(self)
        move_menu = menu.addMenu("Move to")
        if self._role != AVAILABLE:
            act = QAction(AVAILABLE, self)
            act.triggered.connect(lambda: self._move_selected_to(AVAILABLE))
            move_menu.addAction(act)
            move_menu.addSeparator()
        for r in ROLES:
            if r == self._role:
                continue
            act = QAction(f"  {r}", self)
            act.triggered.connect(lambda checked=False, role=r:
                                  self._move_selected_to(role))
            move_menu.addAction(act)
        menu.exec(QCursor.pos())

    def _move_selected_to(self, target_role: str):
        target = self._find_list(target_role)
        if target is None:
            return
        for it in list(self.selectedItems()):
            self.takeItem(self.row(it))
            target.addItem(it)
        if target._single and target.count() > 1:
            avail = self._find_list(AVAILABLE)
            if avail is not None:
                while target.count() > 1:
                    avail.addItem(target.takeItem(0))
        self.itemsMoved.emit()
        target.itemsMoved.emit()


class RolesPanel(QWidget):
    """All-in-one roles assignment widget."""

    changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lists: Dict[str, _RoleListWidget] = {}
        self._counts: Dict[str, QLabel] = {}
        self._df: Optional[pd.DataFrame] = None
        self._build()

    # --------------------------------------------------------- UI building
    def _build(self):
        outer = QHBoxLayout(self)
        outer.setSpacing(10)

        # ---- Available pool ----------------------------------------
        left = QFrame(); left.setProperty("card", True)
        ll = QVBoxLayout(left); ll.setContentsMargins(10, 10, 10, 10); ll.setSpacing(6)
        ttl = QLabel("Available variables"); ttl.setProperty("role", "card-title")
        ll.addWidget(ttl)
        hint = QLabel(
            "Select one or more variables here, then click <b>+</b> on a role "
            "box to assign them.  You can also drag &amp; drop, right-click "
            "for the <i>Move to...</i> menu, or double-click to send to the "
            "focused role.")
        hint.setProperty("role", "hint"); hint.setWordWrap(True)
        ll.addWidget(hint)
        self.available = _RoleListWidget(AVAILABLE)
        self.available.itemDoubleClicked.connect(self._on_double_click)
        self.available.itemsMoved.connect(self._on_changed)
        self._lists[AVAILABLE] = self.available
        ll.addWidget(self.available, 1)

        # Reset all (small button at the bottom)
        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)
        self.btn_reset = QPushButton("Reset all")
        self.btn_reset.setProperty("secondary", True)
        self.btn_reset.setToolTip("Move every variable back to Available")
        self.btn_reset.clicked.connect(self.reset_roles)
        bottom_row.addWidget(self.btn_reset)
        ll.addLayout(bottom_row)
        outer.addWidget(left, 2)

        # ---- Right column: 7 role boxes in a 4x2 grid -------------------
        right = QFrame(); right.setProperty("card", True)
        right_lay = QGridLayout(right)
        right_lay.setSpacing(8); right_lay.setContentsMargins(10, 10, 10, 10)
        title = QLabel("Roles"); title.setProperty("role", "card-title")
        right_lay.addWidget(title, 0, 0, 1, 2)
        primary  = ["DMU", "Inputs", "Outputs", "Intermediates"]
        secondary = ["Undesirable", "Non-discretionary", "Time"]
        for i, role in enumerate(primary):
            right_lay.addWidget(self._make_role_box(role, single=(role == "DMU")),
                                i + 1, 0)
        for i, role in enumerate(secondary):
            right_lay.addWidget(self._make_role_box(role), i + 1, 1)
        right_lay.setRowStretch(len(primary) + 1, 1)
        outer.addWidget(right, 3)

    def _make_role_box(self, role: str, single: bool = False) -> QFrame:
        col = ROLE_COLOR[role]
        box = QFrame(); box.setProperty("card", True)
        lay = QVBoxLayout(box); lay.setContentsMargins(8, 6, 8, 6); lay.setSpacing(4)

        # Header: chip + role name + counter + [+] [-]  buttons
        header = QHBoxLayout(); header.setSpacing(6)
        chip = QLabel("●"); chip.setStyleSheet(f"color:{col};font-size:14pt;")
        header.addWidget(chip)
        ttl = QLabel(role); ttl.setStyleSheet(f"font-weight:600;color:{col};")
        header.addWidget(ttl); header.addStretch(1)
        cnt = QLabel("0"); cnt.setStyleSheet("color:#6C757D;")
        header.addWidget(cnt)

        # Add (+) button — moves selected items from Available to this role
        btn_add = QToolButton(); btn_add.setText("+")
        btn_add.setToolTip(f"Add selected variables from Available to {role}")
        btn_add.setStyleSheet(
            f"QToolButton{{background:{col};color:white;border:none;"
            f"border-radius:4px;font-weight:700;min-width:24px;min-height:22px;"
            f"padding:0 6px;font-size:12pt;}}"
            f"QToolButton:hover{{background:#136683;}}")
        btn_add.clicked.connect(lambda _=False, r=role: self._add_to_role(r))
        header.addWidget(btn_add)

        # Remove (−) button — moves selected items from this role to Available
        btn_rem = QToolButton(); btn_rem.setText("−")
        btn_rem.setToolTip(f"Remove selected variables from {role} (back to Available)")
        btn_rem.setStyleSheet(
            "QToolButton{background:#FFFFFF;color:#5B6776;border:1px solid #D9DEE5;"
            "border-radius:4px;font-weight:700;min-width:24px;min-height:22px;"
            "padding:0 6px;font-size:12pt;}"
            "QToolButton:hover{background:#F5F7FA;color:#1F2A36;}")
        btn_rem.clicked.connect(lambda _=False, r=role: self._remove_from_role(r))
        header.addWidget(btn_rem)
        lay.addLayout(header)

        # The role list
        lst = _RoleListWidget(role, single_item=single)
        lst.setMinimumHeight(58); lst.setMaximumHeight(140)
        lst.setStyleSheet(
            f"_RoleListWidget {{border:1px solid #D9DEE5;border-radius:4px;padding:2px;"
            f"background:#FAFCFD;}}"
            f"_RoleListWidget::item:selected {{background:{col};color:white;}}")
        lst.itemsMoved.connect(self._on_changed)
        lay.addWidget(lst)
        self._lists[role] = lst
        self._counts[role] = cnt
        return box

    # --------------------------------------------------------- public API
    def set_dataframe(self, df: pd.DataFrame, default_dmu: Optional[str] = None,
                      default_role_map: Optional[Dict[str, str]] = None):
        self._df = df
        self.reset_roles()
        for col in df.columns:
            self.available.addItem(_make_item(col, df[col].dtype.kind))

        if default_role_map:
            for col, role in default_role_map.items():
                if role in self._lists and role != AVAILABLE:
                    self._programmatic_move(col, role)
        elif default_dmu is not None and default_dmu in df.columns:
            self._programmatic_move(default_dmu, "DMU")
            for col in df.columns:
                if col == default_dmu: continue
                if df[col].dtype.kind not in NUMERIC_KIND: continue
                low = col.lower()
                if low.startswith(("x", "in", "input")):
                    self._programmatic_move(col, "Inputs")
                elif low.startswith(("y", "out", "output")):
                    self._programmatic_move(col, "Outputs")
                elif low.startswith(("z", "int", "interm")):
                    self._programmatic_move(col, "Intermediates")
        self._refresh_all_counts()

    def reset_roles(self):
        all_items = []
        for lst in self._lists.values():
            while lst.count() > 0:
                all_items.append(lst.takeItem(0))
        if self._df is None:
            self._refresh_all_counts(); return
        order = list(self._df.columns)
        for name in order:
            for i, it in enumerate(all_items):
                if it.text() == name:
                    self.available.addItem(all_items.pop(i))
                    break
        for it in all_items:
            self.available.addItem(it)
        self._refresh_all_counts()

    def roles(self) -> Dict[str, str]:
        result = {}
        for role, lst in self._lists.items():
            if role == AVAILABLE: continue
            for i in range(lst.count()):
                result[lst.item(i).text()] = role
        return result

    def get(self, role: str) -> List[str]:
        lst = self._lists.get(role)
        if lst is None: return []
        return [lst.item(i).text() for i in range(lst.count())]

    def dmu_column(self) -> Optional[str]:
        col = self.get("DMU")
        return col[0] if col else None

    # --------------------------------------------------------- internals
    def _refresh_all_counts(self):
        for role, lst in self._lists.items():
            if role == AVAILABLE: continue
            self._counts[role].setText(str(lst.count()))

    def _on_changed(self):
        self._refresh_all_counts()
        self.changed.emit()

    def _on_double_click(self, item):
        focused_role = None
        for role, lst in self._lists.items():
            if role == AVAILABLE: continue
            if lst.hasFocus():
                focused_role = role; break
        if focused_role is None:
            focused_role = "Inputs"
        self._programmatic_move(item.text(), focused_role)
        self._on_changed()

    def _add_to_role(self, role: str):
        """[+] button: move SELECTED items from Available to *role*."""
        selected = list(self.available.selectedItems())
        if not selected:
            return
        target = self._lists[role]
        for it in selected:
            self.available.takeItem(self.available.row(it))
            target.addItem(it)
        # DMU = single item
        if target._role == "DMU" and target.count() > 1:
            while target.count() > 1:
                self.available.addItem(target.takeItem(0))
        self._on_changed()

    def _remove_from_role(self, role: str):
        """[-] button: move SELECTED items from *role* back to Available."""
        lst = self._lists[role]
        selected = list(lst.selectedItems())
        if not selected:
            # convenience: if nothing selected, remove everything from this role
            for i in reversed(range(lst.count())):
                self.available.addItem(lst.takeItem(i))
        else:
            for it in selected:
                lst.takeItem(lst.row(it))
                self.available.addItem(it)
        self._on_changed()

    def _programmatic_move(self, name: str, dst_role: str):
        for role, lst in self._lists.items():
            for i in range(lst.count()):
                if lst.item(i).text() == name:
                    it = lst.takeItem(i)
                    target = self._lists[dst_role]
                    if dst_role == "DMU" and target.count() > 0:
                        self.available.addItem(target.takeItem(0))
                    target.addItem(it)
                    return
