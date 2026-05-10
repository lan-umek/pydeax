"""Modern QSS stylesheet for pydeax-app.

The stylesheet is parameterised: the user can choose accent palette,
font family and font size from the View → Appearance menu. Defaults
favour a friendly, light academic look (light-blue accent on warm
white surfaces).
"""

# ---------------------------------------------------------------- palettes
# A "palette" defines the accent colour family. Surface / text colours
# are kept consistent across palettes so only the accent + selection
# colours change when the user picks a different theme.

PALETTES = {
    "Light blue": {
        "accent":       "#4A90D2",
        "accent_dark":  "#2C6FA8",
        "accent_light": "#5BA8E0",
        "accent_hover": "#3A82C2",
        "accent_soft":  "#E6F1FA",
        "accent_rgba":  "74, 144, 210",
    },
    "Teal (original)": {
        "accent":       "#0E4D64",
        "accent_dark":  "#0A3B4D",
        "accent_light": "#1A6E8E",
        "accent_hover": "#136683",
        "accent_soft":  "#E6F0F4",
        "accent_rgba":  "14, 77, 100",
    },
    "Indigo": {
        "accent":       "#5C4BA0",
        "accent_dark":  "#42357A",
        "accent_light": "#7A6BB8",
        "accent_hover": "#4F4090",
        "accent_soft":  "#EDEBF5",
        "accent_rgba":  "92, 75, 160",
    },
    "Forest": {
        "accent":       "#2E7D5B",
        "accent_dark":  "#1F5B40",
        "accent_light": "#4A9876",
        "accent_hover": "#266B4D",
        "accent_soft":  "#E6F2EC",
        "accent_rgba":  "46, 125, 91",
    },
    "Slate": {
        "accent":       "#475569",
        "accent_dark":  "#334155",
        "accent_light": "#64748B",
        "accent_hover": "#3D4856",
        "accent_soft":  "#EDF1F5",
        "accent_rgba":  "71, 85, 105",
    },
    "Burgundy": {
        "accent":       "#9C2A4E",
        "accent_dark":  "#7A1F3C",
        "accent_light": "#B5476A",
        "accent_hover": "#85213F",
        "accent_soft":  "#F5E6EB",
        "accent_rgba":  "156, 42, 78",
    },
    "Amber": {
        "accent":       "#C97A1F",
        "accent_dark":  "#8E5615",
        "accent_light": "#E0973F",
        "accent_hover": "#B0691A",
        "accent_soft":  "#FBF0E0",
        "accent_rgba":  "201, 122, 31",
    },
}

DEFAULT_PALETTE      = "Light blue"
DEFAULT_FONT_FAMILY  = "Segoe UI"
DEFAULT_FONT_SIZE    = 10
AVAILABLE_FONTS = [
    "Segoe UI", "Inter", "Roboto", "SF Pro Text", "Helvetica Neue",
    "Calibri", "Arial", "Verdana", "Tahoma", "Cambria",
    "Source Sans Pro", "DejaVu Sans",
]
AVAILABLE_FONT_SIZES = [8, 9, 10, 11, 12, 13, 14, 16]

# ---- shared neutrals (light theme) -------------------------------
SUCCESS         = "#2E933C"
DANGER          = "#C44536"
DANGER_HOVER    = "#A8392B"
WARNING         = "#E0A458"
SURFACE         = "#FFFFFF"
SURFACE_2       = "#F1F4F8"
SURFACE_3       = "#E7ECF2"
BORDER          = "#D5DCE5"
BORDER_STRONG   = "#B7C2CF"
TEXT            = "#1B2632"
TEXT_MUTED      = "#5A6776"
DISABLED_BG     = "#C8D1DB"
DISABLED_FG     = "#8895A4"

# ---- shared neutrals (dark theme) --------------------------------
DARK_SURFACE       = "#1B232C"
DARK_SURFACE_2     = "#13191F"
DARK_SURFACE_3     = "#242E38"
DARK_BORDER        = "#2C3742"
DARK_BORDER_STRONG = "#3A4654"
DARK_TEXT          = "#E5EAEF"
DARK_TEXT_MUTED    = "#94A0AC"
DARK_DISABLED_BG   = "#2C3742"
DARK_DISABLED_FG   = "#5A6776"


# Backwards-compat constants — keep referencing the default palette so
# any external code that still imports ACCENT directly keeps working.
_DEF = PALETTES[DEFAULT_PALETTE]
ACCENT       = _DEF["accent"]
ACCENT_DARK  = _DEF["accent_dark"]
ACCENT_LIGHT = _DEF["accent_light"]
ACCENT_HOVER = _DEF["accent_hover"]
ACCENT_SOFT  = _DEF["accent_soft"]


# ============================================================
# Builder
# ============================================================
def build_stylesheet(palette_name: str = DEFAULT_PALETTE,
                     font_family: str = DEFAULT_FONT_FAMILY,
                     font_size: int = DEFAULT_FONT_SIZE,
                     dark: bool = False) -> str:
    """Compose a full QSS stylesheet from runtime user choices."""
    pal = PALETTES.get(palette_name, PALETTES[DEFAULT_PALETTE])
    accent       = pal["accent"]
    accent_dark  = pal["accent_dark"]
    accent_light = pal["accent_light"]
    accent_hover = pal["accent_hover"]
    accent_soft  = pal["accent_soft"]
    accent_rgba  = pal["accent_rgba"]
    ff = f'"{font_family}", "Segoe UI", "DejaVu Sans", sans-serif'
    fs = int(font_size)

    if dark:
        return _dark_qss(accent, accent_dark, accent_light, accent_hover,
                          accent_soft, accent_rgba, ff, fs)
    return _light_qss(accent, accent_dark, accent_light, accent_hover,
                      accent_soft, accent_rgba, ff, fs)


def get_stylesheet(dark: bool = False) -> str:
    """Backwards-compatible: return default-palette stylesheet."""
    return build_stylesheet(dark=dark)


# ============================================================
# Light QSS
# ============================================================
def _light_qss(accent, accent_dark, accent_light, accent_hover,
               accent_soft, accent_rgba, ff, fs):
    return f"""
* {{
    color: {TEXT};
    font-family: {ff};
    font-size: {fs}pt;
}}

QMainWindow, QDialog {{ background-color: {SURFACE_2}; }}

QToolTip {{
    background-color: {TEXT};
    color: white;
    border: none;
    padding: 6px 10px;
    border-radius: 4px;
    font-size: {fs - 1}pt;
}}

QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    background: {SURFACE};
    top: -1px;
}}
QTabBar {{ qproperty-drawBase: 0; background: transparent; margin-left: 4px; }}
QTabBar::tab {{
    background: transparent;
    padding: 10px 22px;
    margin-right: 2px;
    border: none;
    border-bottom: 3px solid transparent;
    font-weight: 600;
    color: {TEXT_MUTED};
    min-width: 80px;
}}
QTabBar::tab:hover {{
    color: {accent};
    background: rgba({accent_rgba}, 0.08);
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{
    color: {accent};
    border-bottom: 3px solid {accent};
    background: {SURFACE};
}}
QTabBar::tab:disabled {{ color: {DISABLED_FG}; }}

/* ------- Buttons ------- */
QPushButton {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {accent_hover}, stop:1 {accent});
    color: white;
    border: 1px solid {accent_dark};
    padding: 8px 20px;
    border-radius: 8px;
    font-weight: 600;
    min-height: 22px;
}}
QPushButton:hover {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {accent_light}, stop:1 {accent_hover});
    border-color: {accent};
}}
QPushButton:pressed {{
    background: {accent_dark};
    border-color: {accent_dark};
    padding-top: 9px;
    padding-bottom: 7px;
}}
QPushButton:focus {{ outline: none; border: 1.5px solid {accent_light}; }}
QPushButton:disabled {{
    background: {DISABLED_BG};
    color: {DISABLED_FG};
    border-color: {DISABLED_BG};
}}
QPushButton[secondary="true"] {{
    background: {SURFACE};
    color: {accent};
    border: 1.5px solid {accent};
}}
QPushButton[secondary="true"]:hover {{
    background: {accent_soft};
    color: {accent_dark};
    border-color: {accent_dark};
}}
QPushButton[secondary="true"]:pressed {{
    background: rgba({accent_rgba}, 0.18);
    border-color: {accent_dark};
}}
QPushButton[secondary="true"]:disabled {{
    background: {SURFACE};
    color: {DISABLED_FG};
    border-color: {BORDER};
}}
QPushButton[danger="true"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #D25646, stop:1 {DANGER});
    border: 1px solid #8E2F23;
}}
QPushButton[danger="true"]:hover {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {DANGER}, stop:1 {DANGER_HOVER});
}}
QPushButton[danger="true"]:pressed {{ background: #8E2F23; }}
QPushButton[ghost="true"] {{
    background: transparent;
    color: {accent};
    border: none;
    padding: 6px 10px;
    font-weight: 600;
}}
QPushButton[ghost="true"]:hover {{
    background: {accent_soft};
    color: {accent_dark};
}}

QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
    color: {TEXT};
}}
QToolButton:hover {{ background: {SURFACE_3}; border-color: {BORDER}; }}
QToolButton:pressed {{ background: {accent_soft}; }}

/* ------- Inputs ------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit,
QPlainTextEdit, QDateEdit, QTimeEdit, QDateTimeEdit {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    selection-background-color: {accent_light};
    selection-color: white;
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover,
QComboBox:hover, QTextEdit:hover, QPlainTextEdit:hover {{
    border-color: {BORDER_STRONG};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {{
    border: 1.5px solid {accent};
    background: #FBFDFE;
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled, QTextEdit:disabled, QPlainTextEdit:disabled {{
    background: {SURFACE_3};
    color: {DISABLED_FG};
    border-color: {BORDER};
}}
QLineEdit[readOnly="true"] {{ background: {SURFACE_2}; color: {TEXT_MUTED}; }}

QComboBox::drop-down {{
    border: none; width: 22px;
    subcontrol-origin: padding; subcontrol-position: right center;
}}
QComboBox::down-arrow {{
    image: none; width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_MUTED};
    margin-right: 8px;
}}
QComboBox::down-arrow:on {{ border-top-color: {accent}; }}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    selection-background-color: {accent_light};
    selection-color: white;
    padding: 4px;
    outline: 0;
}}
QComboBox QAbstractItemView::item {{ padding: 6px 10px; border-radius: 4px; }}

QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background: transparent; border: none; width: 16px;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: none; width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {TEXT_MUTED};
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: none; width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_MUTED};
}}
QSpinBox::up-arrow:hover, QDoubleSpinBox::up-arrow:hover {{
    border-bottom-color: {accent};
}}
QSpinBox::down-arrow:hover, QDoubleSpinBox::down-arrow:hover {{
    border-top-color: {accent};
}}

/* ------- Labels ------- */
QLabel[role="title"] {{
    font-size: {fs + 8}pt; font-weight: 700; color: {accent};
    padding: 4px 0; letter-spacing: -0.3px;
}}
QLabel[role="subtitle"] {{ font-size: {fs + 1}pt; color: {TEXT_MUTED}; }}
QLabel[role="card-title"] {{
    font-size: {fs + 1}pt; font-weight: 700; color: {accent};
    padding: 4px 0; letter-spacing: 0.2px;
}}
QLabel[role="hint"] {{ color: {TEXT_MUTED}; font-size: {fs - 1}pt; }}
QLabel[role="kpi-value"] {{
    font-size: {fs + 12}pt; font-weight: 700; color: {accent}; padding: 0;
}}
QLabel[role="kpi-label"] {{
    font-size: {fs - 1}pt; color: {TEXT_MUTED};
    text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;
}}
QLabel[role="badge-success"] {{
    background: #E1F2E4; color: {SUCCESS};
    border-radius: 10px; padding: 2px 10px;
    font-weight: 600; font-size: {fs - 1}pt;
}}
QLabel[role="badge-warning"] {{
    background: #FBEDD9; color: #A06A1F;
    border-radius: 10px; padding: 2px 10px;
    font-weight: 600; font-size: {fs - 1}pt;
}}
QLabel[role="badge-danger"] {{
    background: #F8DDD9; color: {DANGER};
    border-radius: 10px; padding: 2px 10px;
    font-weight: 600; font-size: {fs - 1}pt;
}}

/* ------- Cards & GroupBox ------- */
QFrame[card="true"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame[card="accent"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {accent_soft}, stop:1 {SURFACE});
    border: 1px solid {accent};
    border-radius: 10px;
}}

QGroupBox {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 18px;
    padding: 16px 12px 12px 12px;
    font-weight: 700;
    color: {accent};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 8px;
    background: {SURFACE};
    color: {accent};
    font-size: {fs}pt;
    font-weight: 700;
    letter-spacing: 0.3px;
}}

/* ------- Tables ------- */
QHeaderView {{ background: {SURFACE_2}; }}
QHeaderView::section:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {SURFACE_2}, stop:1 {SURFACE_3});
    color: {TEXT};
    padding: 9px 8px;
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    font-weight: 600;
}}
QHeaderView::section:vertical {{
    background-color: {SURFACE};
    color: {TEXT_MUTED};
    padding: 4px 10px;
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    font-weight: 500;
}}
QTableCornerButton::section {{
    background: {SURFACE_2};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
}}
QTableView, QTableWidget, QTreeView {{
    background: {SURFACE};
    alternate-background-color: {SURFACE_2};
    gridline-color: {BORDER};
    selection-background-color: {accent_light};
    selection-color: white;
    border: 1px solid {BORDER};
    border-radius: 8px;
    outline: 0;
}}
QTableView::item, QTreeView::item {{ padding: 6px 4px; }}
QTableView::item:hover, QTreeView::item:hover {{
    background: {accent_soft}; color: {TEXT};
}}
QTableView::item:selected, QTreeView::item:selected {{
    background: {accent_light}; color: white;
}}

/* ------- Lists ------- */
QListWidget, QListView {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px;
    outline: 0;
}}
QListWidget::item, QListView::item {{
    padding: 8px 10px;
    border-radius: 6px;
    margin: 1px 0;
}}
QListWidget::item:hover, QListView::item:hover {{ background: {accent_soft}; }}
QListWidget::item:selected, QListView::item:selected {{
    background: {accent_light}; color: white;
}}

/* ------- Status / Menu ------- */
QStatusBar {{
    background: {SURFACE};
    border-top: 1px solid {BORDER};
    color: {TEXT_MUTED};
    padding: 4px 8px;
}}
QStatusBar::item {{ border: none; }}

QMenuBar {{
    background: {SURFACE};
    border-bottom: 1px solid {BORDER};
    padding: 2px 4px;
}}
QMenuBar::item {{
    padding: 6px 12px;
    border-radius: 4px;
    background: transparent;
}}
QMenuBar::item:selected {{ background: {accent_soft}; color: {accent_dark}; }}
QMenuBar::item:pressed {{ background: {accent_light}; color: white; }}
QMenu {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px;
}}
QMenu::item {{ padding: 7px 22px 7px 28px; border-radius: 5px; }}
QMenu::item:selected {{ background: {accent_light}; color: white; }}
QMenu::item:disabled {{ color: {DISABLED_FG}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}

/* ------- ScrollBars ------- */
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {BORDER_STRONG};
    border-radius: 6px;
    min-height: 24px;
    margin: 2px;
}}
QScrollBar::handle:vertical:hover {{ background: {TEXT_MUTED}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 0; }}
QScrollBar::handle:horizontal {{
    background: {BORDER_STRONG};
    border-radius: 6px;
    min-width: 24px;
    margin: 2px;
}}
QScrollBar::handle:horizontal:hover {{ background: {TEXT_MUTED}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}

/* ------- Check / Radio ------- */
QCheckBox, QRadioButton {{ spacing: 8px; padding: 3px 0; color: {TEXT}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {DISABLED_FG}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; }}
QCheckBox::indicator {{
    border: 1.5px solid {BORDER_STRONG};
    border-radius: 4px;
    background: {SURFACE};
}}
QRadioButton::indicator {{
    border: 1.5px solid {BORDER_STRONG};
    border-radius: 9px;
    background: {SURFACE};
}}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {accent}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QCheckBox::indicator:checked:hover {{ background: {accent_hover}; }}
QRadioButton::indicator:checked {{
    background: {SURFACE};
    border: 4.5px solid {accent};
}}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
    background: {SURFACE_3};
    border-color: {BORDER};
}}

/* ------- Slider / Progress ------- */
QSlider::groove:horizontal {{
    height: 4px; background: {BORDER}; border-radius: 2px;
}}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {SURFACE};
    border: 2px solid {accent};
    width: 16px; height: 16px;
    margin: -7px 0;
    border-radius: 9px;
}}
QSlider::handle:horizontal:hover {{
    border-color: {accent_hover};
    background: {accent_soft};
}}

QProgressBar {{
    background: {SURFACE_3};
    border: 1px solid {BORDER};
    border-radius: 6px;
    text-align: center;
    color: {TEXT};
    height: 18px;
    font-weight: 600;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {accent_light}, stop:1 {accent});
    border-radius: 5px;
    margin: 1px;
}}

/* ------- Misc ------- */
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:horizontal {{ width: 1px; margin: 0 4px; }}
QSplitter::handle:vertical {{ height: 1px; margin: 4px 0; }}
QSplitter::handle:hover {{ background: {accent_light}; }}
QFrame[role="separator"] {{ background: {BORDER}; max-height: 1px; margin: 4px 0; }}
QToolBar {{
    background: {SURFACE};
    border-bottom: 1px solid {BORDER};
    padding: 4px;
    spacing: 4px;
}}
QToolBar::separator {{ background: {BORDER}; width: 1px; margin: 4px 6px; }}
"""


# ============================================================
# Dark QSS
# ============================================================
def _dark_qss(accent, accent_dark, accent_light, accent_hover,
              accent_soft, accent_rgba, ff, fs):
    # In dark mode we use the lighter accent as the main brand colour
    # because the darker shade disappears against the dark surface.
    a = accent_light
    a_dark = accent
    a_hover = accent_hover
    a_soft = "#1E2C36"
    return f"""
* {{
    color: {DARK_TEXT};
    font-family: {ff};
    font-size: {fs}pt;
}}
QMainWindow, QDialog {{ background-color: {DARK_SURFACE_2}; }}
QToolTip {{
    background: {DARK_SURFACE}; color: {DARK_TEXT};
    border: 1px solid {DARK_BORDER}; padding: 6px 10px; border-radius: 4px;
}}

QTabWidget::pane {{
    border: 1px solid {DARK_BORDER}; border-radius: 10px;
    background: {DARK_SURFACE}; top: -1px;
}}
QTabBar::tab {{
    padding: 10px 22px; background: transparent;
    color: {DARK_TEXT_MUTED}; border-bottom: 3px solid transparent;
    font-weight: 600; margin-right: 2px;
}}
QTabBar::tab:hover {{
    color: {a}; background: {a_soft};
    border-top-left-radius: 6px; border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{
    color: {a}; border-bottom: 3px solid {a};
    background: {DARK_SURFACE};
}}

QFrame[card="true"] {{
    background: {DARK_SURFACE}; border: 1px solid {DARK_BORDER};
    border-radius: 10px;
}}

QPushButton {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 {a}, stop:1 {a_dark});
    color: #0E1A22;
    padding: 8px 20px;
    border-radius: 8px;
    font-weight: 700;
    border: 1px solid {a_hover};
    min-height: 22px;
}}
QPushButton:hover {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #C5DEEC, stop:1 {a});
}}
QPushButton:pressed {{
    background: {a_dark};
    padding-top: 9px; padding-bottom: 7px;
}}
QPushButton:disabled {{
    background: {DARK_DISABLED_BG};
    color: {DARK_DISABLED_FG};
    border-color: {DARK_DISABLED_BG};
}}
QPushButton[secondary="true"] {{
    background: transparent;
    color: {a};
    border: 1.5px solid {a};
}}
QPushButton[secondary="true"]:hover {{
    background: {a_soft};
    color: {a};
}}
QPushButton[danger="true"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #E07670, stop:1 #B85650);
    color: white;
    border: 1px solid #8E2F23;
}}
QPushButton[ghost="true"] {{
    background: transparent;
    color: {a};
    border: none;
    padding: 6px 10px;
    font-weight: 600;
}}
QPushButton[ghost="true"]:hover {{ background: {a_soft}; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit,
QListWidget, QTableView, QTableWidget, QTreeView {{
    background: {DARK_SURFACE};
    color: {DARK_TEXT};
    border: 1px solid {DARK_BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    selection-background-color: {a};
    selection-color: #0E1A22;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QTextEdit:focus, QPlainTextEdit:focus {{ border: 1.5px solid {a}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{
    image: none; width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {DARK_TEXT_MUTED};
    margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background: {DARK_SURFACE};
    border: 1px solid {DARK_BORDER};
    border-radius: 6px;
    selection-background-color: {a};
    selection-color: #0E1A22;
    padding: 4px;
}}

QHeaderView::section {{
    background: {DARK_SURFACE_3};
    color: {a};
    padding: 9px 8px;
    border: 0;
    border-right: 1px solid {DARK_BORDER};
    border-bottom: 1px solid {DARK_BORDER};
    font-weight: 600;
}}
QTableView::item:hover, QTreeView::item:hover {{ background: {a_soft}; }}

QLabel[role="title"]      {{ color: {a}; font-size: {fs + 8}pt; font-weight: 700; }}
QLabel[role="subtitle"]   {{ color: {DARK_TEXT_MUTED}; font-size: {fs + 1}pt; }}
QLabel[role="card-title"] {{ color: {a}; font-size: {fs + 1}pt; font-weight: 700; }}
QLabel[role="hint"]       {{ color: {DARK_TEXT_MUTED}; font-size: {fs - 1}pt; }}
QLabel[role="kpi-value"]  {{ color: {a}; font-size: {fs + 12}pt; font-weight: 700; }}
QLabel[role="kpi-label"]  {{ color: {DARK_TEXT_MUTED}; font-size: {fs - 1}pt; font-weight: 600; }}

QGroupBox {{
    background: {DARK_SURFACE};
    border: 1px solid {DARK_BORDER};
    border-radius: 10px;
    margin-top: 18px;
    padding: 16px 12px 12px 12px;
    font-weight: 700;
    color: {a};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 8px;
    background: {DARK_SURFACE};
    color: {a};
    font-weight: 700;
}}

QMenuBar {{ background: {DARK_SURFACE}; color: {DARK_TEXT}; border-bottom: 1px solid {DARK_BORDER}; }}
QMenuBar::item {{ padding: 6px 12px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {a_soft}; color: {a}; }}
QMenu {{
    background: {DARK_SURFACE};
    color: {DARK_TEXT};
    border: 1px solid {DARK_BORDER};
    border-radius: 8px;
    padding: 6px;
}}
QMenu::item {{ padding: 7px 22px; border-radius: 5px; }}
QMenu::item:selected {{ background: {a}; color: #0E1A22; }}
QMenu::separator {{ height: 1px; background: {DARK_BORDER}; margin: 4px 8px; }}

QStatusBar {{
    background: {DARK_SURFACE};
    border-top: 1px solid {DARK_BORDER};
    color: {DARK_TEXT_MUTED};
}}

QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical, QScrollBar:horizontal {{ background: transparent; }}
QScrollBar:vertical {{ width: 12px; }}
QScrollBar:horizontal {{ height: 12px; }}
QScrollBar::handle {{
    background: {DARK_BORDER_STRONG};
    border-radius: 6px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::handle:hover {{ background: {a}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}

QCheckBox, QRadioButton {{ spacing: 8px; padding: 3px 0; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; }}
QCheckBox::indicator {{
    border: 1.5px solid {DARK_BORDER_STRONG};
    border-radius: 4px;
    background: {DARK_SURFACE};
}}
QRadioButton::indicator {{
    border: 1.5px solid {DARK_BORDER_STRONG};
    border-radius: 9px;
    background: {DARK_SURFACE};
}}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {a}; }}
QCheckBox::indicator:checked {{ background: {a}; border-color: {a}; }}
QRadioButton::indicator:checked {{
    background: {DARK_SURFACE};
    border: 4.5px solid {a};
}}

QSlider::groove:horizontal {{
    height: 4px; background: {DARK_BORDER}; border-radius: 2px;
}}
QSlider::sub-page:horizontal {{ background: {a}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {DARK_SURFACE};
    border: 2px solid {a};
    width: 16px; height: 16px;
    margin: -7px 0;
    border-radius: 9px;
}}

QProgressBar {{
    background: {DARK_SURFACE_3};
    border: 1px solid {DARK_BORDER};
    border-radius: 6px;
    text-align: center;
    color: {DARK_TEXT};
    height: 18px;
    font-weight: 600;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {a}, stop:1 {a_dark});
    border-radius: 5px;
    margin: 1px;
}}

QSplitter::handle {{ background: {DARK_BORDER}; }}
QSplitter::handle:horizontal {{ width: 1px; margin: 0 4px; }}
QSplitter::handle:vertical {{ height: 1px; margin: 4px 0; }}
QSplitter::handle:hover {{ background: {a}; }}
"""


# Backwards-compat module-level strings (default appearance)
STYLESHEET      = build_stylesheet()
STYLESHEET_DARK = build_stylesheet(dark=True)
