"""
Plot panel — embeds a matplotlib canvas with a side panel of customisations
and an export-to-file toolbar (PNG / PDF / SVG / JPG).

The panel is *generic*: a parent class supplies a ``replot(ax, opts)``
callable.  Children just rebuild their figure on every option change.
"""

from __future__ import annotations
from typing import Callable, Optional, Dict, Any
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

from PySide6.QtCore import Qt, Signal, QPoint
from PySide6.QtGui import QColor, QIcon, QAction, QGuiApplication, QCursor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QComboBox, QCheckBox, QFrame, QFormLayout, QFileDialog, QColorDialog,
    QSizePolicy, QGroupBox, QSpinBox, QDoubleSpinBox, QScrollArea, QGridLayout,
    QMenu, QApplication,
)


PALETTES = {
    "Default":   ["#0E4D64", "#2E933C", "#C44536", "#E0A458", "#7B5EA7", "#1A6E8E"],
    "Cool":      ["#264653", "#2A9D8F", "#8AB17D", "#1E6091", "#52B788", "#76C893"],
    "Warm":      ["#9B2226", "#BB3E03", "#CA6702", "#EE9B00", "#E9C46A", "#F4A261"],
    "Pastel":    ["#A8DADC", "#FFB4A2", "#B5EAD7", "#FFDAC1", "#C7CEEA", "#E2F0CB"],
    "Mono blue": ["#08306B", "#08519C", "#2171B5", "#4292C6", "#6BAED6", "#9ECAE1"],
    "Colorblind":["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#F0E442"],
}


class PlotPanel(QWidget):
    """Customisable matplotlib panel.

    Subclasses (or callers) provide a ``replot_callback(ax, opts)`` that
    draws on the supplied Axes.  ``opts`` is a dict with current options.
    """

    def __init__(self, plot_id: str = "plot",
                 default_title: str = "",
                 default_xlabel: str = "",
                 default_ylabel: str = "",
                 replot_callback: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._id = plot_id
        self._cb = replot_callback
        self._opts: Dict[str, Any] = {
            "title":   default_title,
            "xlabel":  default_xlabel,
            "ylabel":  default_ylabel,
            "palette": "Default",
            "color":   PALETTES["Default"][0],   # primary (e.g. inefficient bars)
            "color2":  PALETTES["Default"][1],   # secondary (e.g. efficient bars / mean line)
            "grid":    True,
            "legend":  True,
            "labels":  False,
            "show_mean": True,    # for histogram-style plots: mean line on/off
            "fontsize": 10,
            "figwidth": 8.0,
            "figheight": 5.0,
            "dpi": 110,
        }
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        outer = QHBoxLayout(self)
        outer.setSpacing(8); outer.setContentsMargins(0, 0, 0, 0)

        # ---- LEFT: canvas + toolbar
        canvas_box = QFrame(); canvas_box.setProperty("card", True)
        canvas_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        cb_lay = QVBoxLayout(canvas_box); cb_lay.setContentsMargins(8, 8, 8, 8)
        # Figure starts with a sensible size but we let Qt resize it freely.
        self.fig = Figure(figsize=(self._opts["figwidth"],
                                   self._opts["figheight"]),
                           dpi=self._opts["dpi"], tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumSize(420, 320)
        # automatically re-fit layout whenever the canvas resizes
        self.canvas.mpl_connect("resize_event", lambda evt: self._on_canvas_resize())
        # right-click on canvas -> Save / Copy menu
        self.canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._show_canvas_menu)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        cb_lay.addWidget(self.toolbar, 0)
        cb_lay.addWidget(self.canvas, 1)
        outer.addWidget(canvas_box, 4)

        # ---- RIGHT: options panel (in a scroll area so nothing is ever clipped)
        side_inner = QFrame(); side_inner.setProperty("card", True)
        s_lay = QVBoxLayout(side_inner)
        s_lay.setContentsMargins(12, 12, 12, 12); s_lay.setSpacing(10)
        ttl = QLabel("Chart options"); ttl.setProperty("role", "card-title")
        s_lay.addWidget(ttl)

        def _form_layout(parent):
            f = QFormLayout(parent)
            f.setContentsMargins(10, 16, 10, 8)
            f.setHorizontalSpacing(10); f.setVerticalSpacing(8)
            f.setLabelAlignment(Qt.AlignLeft)
            f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            f.setRowWrapPolicy(QFormLayout.WrapLongRows)
            return f

        # Titles & labels group
        gb1 = QGroupBox("Titles & labels"); f1 = _form_layout(gb1)
        self.ed_title  = QLineEdit(self._opts["title"]);  self.ed_title.editingFinished.connect(self._sync)
        self.ed_xlabel = QLineEdit(self._opts["xlabel"]); self.ed_xlabel.editingFinished.connect(self._sync)
        self.ed_ylabel = QLineEdit(self._opts["ylabel"]); self.ed_ylabel.editingFinished.connect(self._sync)
        for w in (self.ed_title, self.ed_xlabel, self.ed_ylabel):
            w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            w.setMinimumWidth(140)
        f1.addRow("Title:",  self.ed_title)
        f1.addRow("X axis:", self.ed_xlabel)
        f1.addRow("Y axis:", self.ed_ylabel)
        s_lay.addWidget(gb1)

        # Colours group
        gb2 = QGroupBox("Colours"); f2 = _form_layout(gb2)
        self.cb_palette = QComboBox(); self.cb_palette.addItems(list(PALETTES.keys()))
        self.cb_palette.setCurrentText(self._opts["palette"])
        self.cb_palette.currentTextChanged.connect(self._on_palette)
        self.cb_palette.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        f2.addRow("Palette:", self.cb_palette)

        # Primary (e.g. inefficient bars / hist bars)
        primary_box = QWidget(); pbl = QHBoxLayout(primary_box)
        pbl.setContentsMargins(0, 0, 0, 0); pbl.setSpacing(6)
        self.btn_color = QPushButton("Pick…"); self.btn_color.setProperty("secondary", True)
        self.btn_color.clicked.connect(self._pick_color)
        self.lbl_color = QLabel(); self.lbl_color.setFixedSize(28, 22)
        self._set_swatch(self.lbl_color, self._opts["color"])
        pbl.addWidget(self.btn_color); pbl.addWidget(self.lbl_color); pbl.addStretch(1)
        f2.addRow("Primary:", primary_box)

        # Secondary (e.g. efficient bars / mean line)
        secondary_box = QWidget(); sbl = QHBoxLayout(secondary_box)
        sbl.setContentsMargins(0, 0, 0, 0); sbl.setSpacing(6)
        self.btn_color2 = QPushButton("Pick…"); self.btn_color2.setProperty("secondary", True)
        self.btn_color2.clicked.connect(self._pick_color2)
        self.lbl_color2 = QLabel(); self.lbl_color2.setFixedSize(28, 22)
        self._set_swatch(self.lbl_color2, self._opts["color2"])
        sbl.addWidget(self.btn_color2); sbl.addWidget(self.lbl_color2); sbl.addStretch(1)
        f2.addRow("Secondary:", secondary_box)
        s_lay.addWidget(gb2)

        # Toggles group
        gb3 = QGroupBox("Display")
        f3 = QVBoxLayout(gb3); f3.setContentsMargins(10, 16, 10, 8); f3.setSpacing(8)
        self.ck_grid = QCheckBox("Show gridlines"); self.ck_grid.setChecked(self._opts["grid"])
        self.ck_grid.toggled.connect(self._sync)
        self.ck_legend = QCheckBox("Show legend"); self.ck_legend.setChecked(self._opts["legend"])
        self.ck_legend.toggled.connect(self._sync)
        self.ck_labels = QCheckBox("Show data labels"); self.ck_labels.setChecked(self._opts["labels"])
        self.ck_labels.toggled.connect(self._sync)
        self.ck_mean = QCheckBox("Show mean line"); self.ck_mean.setChecked(self._opts["show_mean"])
        self.ck_mean.toggled.connect(self._sync)
        self.ck_mean.setToolTip("Histograms / distribution plots: draw a vertical line at the mean.")
        f3.addWidget(self.ck_grid); f3.addWidget(self.ck_legend)
        f3.addWidget(self.ck_labels); f3.addWidget(self.ck_mean)
        s_lay.addWidget(gb3)

        # Size group — applies to EXPORT only
        gb4 = QGroupBox("Export size && font"); f4 = _form_layout(gb4)
        self.sb_w = QDoubleSpinBox(); self.sb_w.setRange(2, 30); self.sb_w.setValue(self._opts["figwidth"])
        self.sb_w.valueChanged.connect(self._sync)
        self.sb_h = QDoubleSpinBox(); self.sb_h.setRange(2, 30); self.sb_h.setValue(self._opts["figheight"])
        self.sb_h.valueChanged.connect(self._sync)
        self.sb_dpi = QSpinBox(); self.sb_dpi.setRange(72, 600); self.sb_dpi.setValue(self._opts["dpi"])
        self.sb_dpi.valueChanged.connect(self._sync)
        self.sb_fs = QSpinBox(); self.sb_fs.setRange(6, 24); self.sb_fs.setValue(self._opts["fontsize"])
        self.sb_fs.valueChanged.connect(self._sync)
        for w in (self.sb_w, self.sb_h, self.sb_dpi, self.sb_fs):
            w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            w.setMinimumWidth(90)
        f4.addRow("Width (in):", self.sb_w)
        f4.addRow("Height (in):", self.sb_h)
        f4.addRow("DPI:", self.sb_dpi)
        f4.addRow("Font size:", self.sb_fs)
        hint = QLabel("Width / height / DPI apply to exported files.\n"
                      "On-screen view scales with the window.")
        hint.setProperty("role", "hint"); hint.setWordWrap(True)
        s_lay.addWidget(gb4); s_lay.addWidget(hint)

        # Export group — 2x2 grid so buttons never clip when panel is narrow
        gb5 = QGroupBox("Export")
        gl5 = QGridLayout(gb5); gl5.setContentsMargins(10, 16, 10, 10)
        gl5.setHorizontalSpacing(8); gl5.setVerticalSpacing(8)
        for i, ext in enumerate(("PNG", "PDF", "SVG", "JPG")):
            b = QPushButton(ext)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.clicked.connect(lambda _=False, e=ext: self.export(e.lower()))
            gl5.addWidget(b, i // 2, i % 2)
        s_lay.addWidget(gb5)

        # Interactive Plotly view (opens in default browser)
        gb_iv = QGroupBox("Interactive view")
        gv_l = QVBoxLayout(gb_iv); gv_l.setContentsMargins(10, 16, 10, 10)
        self.btn_plotly = QPushButton("> Open as interactive Plotly")
        self.btn_plotly.setProperty("secondary", True)
        self.btn_plotly.setToolTip(
            "Render this chart as an interactive Plotly figure and open "
            "it in your default browser. The static matplotlib chart "
            "above stays unchanged - both engines coexist.")
        self.btn_plotly.clicked.connect(self._open_as_plotly)
        gv_l.addWidget(self.btn_plotly)
        s_lay.addWidget(gb_iv)
        s_lay.addStretch(1)

        # Wrap in a scroll area
        scroll = QScrollArea()
        scroll.setWidget(side_inner)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(320)
        scroll.setMaximumWidth(420)
        scroll.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        outer.addWidget(scroll, 0)

    # ------------------------------------------------------------------ helpers
    def _set_swatch(self, label, color):
        label.setStyleSheet(
            f"background:{color};border:1px solid #888;border-radius:3px;")

    def _on_palette(self, name):
        self._opts["palette"] = name
        self._opts["color"]  = PALETTES[name][0]
        self._opts["color2"] = PALETTES[name][1] if len(PALETTES[name]) > 1 \
                               else PALETTES[name][0]
        self._set_swatch(self.lbl_color,  self._opts["color"])
        self._set_swatch(self.lbl_color2, self._opts["color2"])
        self._sync()

    def _pick_color(self):
        c = QColorDialog.getColor(QColor(self._opts["color"]), self, "Primary colour")
        if c.isValid():
            self._opts["color"] = c.name()
            self._set_swatch(self.lbl_color, self._opts["color"])
            self._sync()

    def _pick_color2(self):
        c = QColorDialog.getColor(QColor(self._opts["color2"]), self, "Secondary colour")
        if c.isValid():
            self._opts["color2"] = c.name()
            self._set_swatch(self.lbl_color2, self._opts["color2"])
            self._sync()

    def _sync(self, *args):
        self._opts.update({
            "title":  self.ed_title.text(),
            "xlabel": self.ed_xlabel.text(),
            "ylabel": self.ed_ylabel.text(),
            "grid":   self.ck_grid.isChecked(),
            "legend": self.ck_legend.isChecked(),
            "labels": self.ck_labels.isChecked(),
            "show_mean": self.ck_mean.isChecked(),
            "figwidth":  self.sb_w.value(),
            "figheight": self.sb_h.value(),
            "dpi": self.sb_dpi.value(),
            "fontsize": self.sb_fs.value(),
        })
        # NOTE: do NOT call self.fig.set_size_inches() here — that locks the
        # figure to a fixed size and breaks Qt canvas resizing.  The user's
        # width/height/DPI are only applied at export time (see :meth:`export`).
        self.replot()

    def set_replot_callback(self, fn: Callable[[Any, Dict[str, Any]], None]):
        self._cb = fn
        self.replot()

    def _on_canvas_resize(self):
        """Re-tighten layout when Qt resizes the canvas (window resize)."""
        try:
            self.fig.tight_layout()
            self.canvas.draw_idle()
        except Exception:
            pass

    # ------------------------------------------------------------------ canvas right-click
    def _show_canvas_menu(self, pos: QPoint):
        """Right-click on the figure → Save / Copy menu."""
        menu = QMenu(self.canvas)
        a_png = QAction("Save as PNG…", self.canvas)
        a_png.triggered.connect(lambda: self.export("png"))
        menu.addAction(a_png)
        a_pdf = QAction("Save as PDF…", self.canvas)
        a_pdf.triggered.connect(lambda: self.export("pdf"))
        menu.addAction(a_pdf)
        a_svg = QAction("Save as SVG…", self.canvas)
        a_svg.triggered.connect(lambda: self.export("svg"))
        menu.addAction(a_svg)
        a_jpg = QAction("Save as JPG…", self.canvas)
        a_jpg.triggered.connect(lambda: self.export("jpg"))
        menu.addAction(a_jpg)
        menu.addSeparator()
        a_copy = QAction("Copy image to clipboard", self.canvas)
        a_copy.triggered.connect(self._copy_to_clipboard)
        menu.addAction(a_copy)
        a_data = QAction("Copy figure data (PNG bytes) to clipboard", self.canvas)
        a_data.setEnabled(True)
        a_data.triggered.connect(self._copy_to_clipboard)
        menu.addSeparator()
        a_ai = QAction("AI describe this chart...", self.canvas)
        a_ai.triggered.connect(self._ai_describe)
        menu.addAction(a_ai)
        # Show
        menu.exec(self.canvas.mapToGlobal(pos))

    def _ai_describe(self):
        try:
            from .ai_dialog import load_settings, AIDescribeDialog
            from ...ai import describe_figure, DEFAULT_PROMPTS, chat_complete_vision
            import io, base64
        except ImportError as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "AI describe", f"AI module unavailable: {e}")
            return
        settings = load_settings()
        if not settings.api_key:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "AI describe",
                                  "No API key set. Open File -> AI Settings to configure.")
            return
        # Snapshot figure
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode("ascii")
        _title = self._opts.get("title", "")
        default_prompt = DEFAULT_PROMPTS["figure"].format(
            context=f"Chart id: {self._id}. Title: {_title}.")
        def runner(prompt):
            return chat_complete_vision(prompt, img_b64, settings=settings)
        dlg = AIDescribeDialog(default_prompt, runner, parent=self,
                                 title=f"AI describe - {self._id}")
        dlg.exec()

    def _copy_to_clipboard(self):
        """Copy the rendered figure as a QPixmap to the system clipboard."""
        try:
            pix = self.canvas.grab()  # QPixmap of the whole canvas
            QGuiApplication.clipboard().setPixmap(pix)
            from PySide6.QtWidgets import QToolTip
            QToolTip.showText(QCursor.pos(), "Image copied to clipboard")
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Copy failed", str(e))

    def replot(self):
        if self._cb is None:
            return
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        try:
            self._cb(ax, self._opts)
        except Exception as e:
            ax.text(0.5, 0.5, f"Plot error:\n{e}", ha="center", va="center",
                    transform=ax.transAxes, color="#C44536")
        ax.set_title(self._opts["title"], fontsize=self._opts["fontsize"] + 2,
                     fontweight="bold")
        if self._opts["xlabel"]:
            ax.set_xlabel(self._opts["xlabel"], fontsize=self._opts["fontsize"])
        if self._opts["ylabel"]:
            ax.set_ylabel(self._opts["ylabel"], fontsize=self._opts["fontsize"])
        ax.tick_params(labelsize=self._opts["fontsize"] - 1)

        # --- gridlines: explicitly toggle visibility on every axis ---
        # `ax.grid(False)` in some matplotlib builds is ignored if rcParams
        # has axes.grid=True; toggling visibility on the line objects is more
        # reliable.
        if self._opts["grid"]:
            ax.grid(True, which="major", axis="both", alpha=0.3, linestyle="--")
        else:
            ax.grid(False)
        for gl in ax.get_xgridlines() + ax.get_ygridlines():
            gl.set_visible(self._opts["grid"])

        # --- legend ---
        # Cache the labels/handles whenever a legend exists, so that toggling
        # off and on can rebuild it. Some plots create the legend explicitly
        # (e.g. ax.legend(["a","b"])) and lose label= info on the artists.
        leg = ax.get_legend()
        if leg is not None:
            try:
                cached_labels = [t.get_text() for t in leg.get_texts()]
                self._cached_legend_labels = cached_labels
            except Exception:
                pass

        if not self._opts["legend"]:
            if leg is not None:
                leg.remove()
        else:
            # Try labels declared on artists first, then fall back to cache
            handles, labels = ax.get_legend_handles_labels()
            if handles and leg is None:
                ax.legend(fontsize=self._opts["fontsize"] - 1)
            elif leg is None and getattr(self, "_cached_legend_labels", None):
                # Recreate legend from cached labels using current artists
                lines = [ln for ln in ax.get_lines() if ln.get_label()
                          and not ln.get_label().startswith("_")]
                if not lines:
                    lines = ax.get_lines()
                if lines:
                    ax.legend(lines[: len(self._cached_legend_labels)],
                                self._cached_legend_labels,
                                fontsize=self._opts["fontsize"] - 1)

        # Toggle colorbar visibility together with legend (treat colorbar
        # as the "legend equivalent" for heatmaps / continuous-colour plots).
        for child in ax.figure.axes:
            if child is ax:
                continue
            # matplotlib marks colorbar axes with this attribute
            if getattr(child, "_colorbar", None) is not None or \
                    child.get_label() == "<colorbar>":
                child.set_visible(self._opts["legend"])

        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ export
    # ----------------------------------------------------------- Plotly
    def set_plotly_data(self, **kwargs):
        """Stash whatever the parent computed for matplotlib so the
        Plotly button can reuse it. Each chart type stores a
        different bundle (frontier coords, efficiency vector,
        reference matrix, ...). This is a generic key-value store.
        """
        if not hasattr(self, "_plotly_payload"):
            self._plotly_payload = {}
        self._plotly_payload.update(kwargs)

    def _open_as_plotly(self):
        """Build the equivalent Plotly figure for this chart and open
        it in the default browser. Each plot_id maps to a different
        function from pydeax.viz.interactive."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Plotly not installed",
                "Interactive Plotly views require the plotly package.\n\n"
                "Install with:\n  pip install plotly")
            return
        if not hasattr(self, "_plotly_payload") or not self._plotly_payload:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "Open as Plotly",
                "Run an analysis first - there's nothing to plot yet.")
            return
        try:
            fig = self._build_plotly_figure()
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Plotly figure failed", str(e))
            return
        # Write to temp HTML and open in default browser
        import tempfile, webbrowser
        tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False,
                                            mode="w", encoding="utf-8")
        fig.write_html(tmp.name, include_plotlyjs="cdn",
                        full_html=True, auto_open=False)
        tmp.close()
        webbrowser.open(f"file://{tmp.name}")

    def _build_plotly_figure(self):
        """Dispatch by plot_id to the matching pydeax.viz.interactive
        function, with the payload that the parent stored via
        set_plotly_data()."""
        from ...viz import interactive as iv
        import plotly.graph_objects as go
        import numpy as np
        p = self._plotly_payload
        pid = self._id

        # ---- efficiency_bar ----
        if pid == "efficiency_bar":
            eff = np.asarray(p.get("efficiency", []), dtype=float)
            names = list(p.get("dmu_names",
                                  [f"DMU{i+1}" for i in range(len(eff))]))
            order = np.argsort(eff)
            colors = ["#2E933C" if v > 0.999 else "#0F4C5C" for v in eff[order]]
            fig = go.Figure(go.Bar(
                x=eff[order], y=[names[i] for i in order],
                orientation="h", marker_color=colors,
                hovertemplate="<b>%{y}</b><br>eff %{x:.4f}<extra></extra>"))
            fig.update_layout(title="Efficiency scores",
                                xaxis_title="efficiency", height=600)
            return fig

        # ---- efficiency_hist ----
        if pid == "efficiency_hist":
            eff = np.asarray(p.get("efficiency", []), dtype=float)
            fig = go.Figure(go.Histogram(x=eff, nbinsx=20,
                                            marker_color="#0F4C5C"))
            fig.add_vline(x=float(np.nanmean(eff)), line_dash="dash",
                            line_color="#C44536",
                            annotation_text=f"mean = {np.nanmean(eff):.3f}")
            fig.update_layout(title="Efficiency distribution",
                                xaxis_title="efficiency", yaxis_title="count",
                                height=480)
            return fig

        # ---- frontier 2D / 3D ----
        if pid == "frontier":
            X = p.get("X"); Y = p.get("Y"); eff = p.get("efficiency")
            names = p.get("dmu_names")
            if X is None or Y is None:
                raise ValueError("Frontier needs X and Y data.")
            X = np.asarray(X, float); Y = np.asarray(Y, float)
            if X.shape[1] >= 2:
                return iv.plot_frontier_3d(X, Y, efficiency=eff,
                                              dmu_names=names,
                                              title="Frontier (3D, interactive)")
            # 1 input -> 2D scatter
            fig = go.Figure(go.Scatter(
                x=X[:, 0], y=Y[:, 0], mode="markers+text",
                text=names,
                marker=dict(size=10, color=eff, colorscale="Viridis",
                              showscale=eff is not None,
                              colorbar=dict(title="eff")
                              if eff is not None else None),
                hovertemplate="<b>%{text}</b><br>x %{x:.2f}<br>"
                                "y %{y:.2f}<extra></extra>"))
            fig.update_layout(title="Frontier (interactive)",
                                xaxis_title="input", yaxis_title="output",
                                height=520)
            return fig

        # ---- reference_set ----
        if pid == "reference_set":
            res = p.get("result")
            if res is None:
                raise ValueError("No DEAResult for reference_set.")
            return iv.plot_reference_network(res,
                                                dmu_names=p.get("dmu_names"),
                                                title="Reference network "
                                                      "(interactive)")

        # ---- slacks ----
        if pid == "slacks":
            res = p.get("result"); o = int(p.get("dmu_index", 0))
            if res is None:
                raise ValueError("No DEAResult for slacks.")
            return iv.plot_slack_waterfall(res, o,
                                              dmu_names=p.get("dmu_names"),
                                              input_names=p.get("input_names"),
                                              output_names=p.get("output_names"))

        # ---- generic fallback: efficiency bar ----
        eff = p.get("efficiency")
        if eff is not None:
            return self._build_plotly_figure_for_eff(eff,
                                                       p.get("dmu_names"))
        raise ValueError(f"No Plotly mapping for plot_id={self._id!r}; "
                              "supply set_plotly_data(...) before clicking Plotly.")

    def _build_plotly_figure_for_eff(self, eff, dmu_names=None):
        """Generic horizontal-bar plotly fallback for any efficiency vector."""
        import numpy as np
        import plotly.graph_objects as go
        eff = np.asarray(eff, dtype=float)
        n = len(eff)
        names = list(dmu_names) if dmu_names is not None else [f"DMU_{i}" for i in range(n)]
        fig = go.Figure(go.Bar(
            x=eff, y=names, orientation="h",
            marker_color=["#2E933C" if e > 0.999 else "#C44536" for e in eff],
            hovertemplate="<b>%{y}</b><br>eff %{x:.4f}<extra></extra>"))
        fig.update_layout(title="Efficiency scores",
                            xaxis_title="efficiency",
                            height=max(400, 22 * n + 100))
        return fig
