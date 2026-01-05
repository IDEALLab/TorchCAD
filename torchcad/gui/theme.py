"""GUI look: app stylesheet in the TorchCAD brand colors + Lucide ribbon icons."""

import sys
import tempfile
from pathlib import Path

BRAND = "#2563eb"
_ICON_DIR = Path(__file__).parent / "icons"

# Ribbon button label -> Lucide icon file name (icons/<name>.svg).
_ICON_NAMES = {
    "Bounds": "scan",
    "Origin": "axis-3d",
    "Curves": "spline",
    "Workplanes": "layers",
    "Normals": "arrow-up-from-line",
    "Outlines": "box",
    "Mesh": "mesh",
    "Shade faces": "shade-faces",
    "Remesh": "rotate-cw",
    "Save": "save",
    "Worst case": "scan-search",
    "Settings": "sliders-horizontal",
    "Lighting": "lightbulb",
    "Background": "square",
    "View cube": "rotate-3d",
    "Compute": "play",
    "Constraint": "link",
    "Solve": "play",
    "Clear": "eraser",
    "Export STL": "upload",
    "Export OBJ": "upload",
    "Import Mesh…": "download",
    "Advanced…": "settings-2",
    "Cancel": "x",
    "Load params…": "folder-open",
    "Exit params mode": "log-out",
    "Reset": "rotate-ccw",
    "Front": "arrow-left",
    "Back": "arrow-right",
    "Right": "arrow-left",
    "Left": "arrow-right",
    "Top": "arrow-down",
    "Bottom": "arrow-up",
    "Isometric": "move-3d",
}

# Zinc neutrals + brand blue, as on the landing page.
_TOKENS = {
    False: {
        "bg": "#fafafa",
        "panel": "#ffffff",
        "border": "#e4e4e7",
        "hover": "#f4f4f5",
        "checked": "#dbeafe",
        "text": "#09090b",
        "muted": "#71717a",
    },
    True: {
        "bg": "#09090b",
        "panel": "#18181b",
        "border": "#27272a",
        "hover": "#27272a",
        "checked": "#1e3a8a",
        "text": "#fafafa",
        "muted": "#a1a1aa",
    },
}

_buttons: list = []  # ribbon buttons, recolored on theme change


def _svg_url(name: str, color: str, stroke: str = "2") -> str:
    """Write icon ``name`` in ``color`` to a temp file for QSS ``url()``."""
    svg = (_ICON_DIR / f"{name}.svg").read_text().replace("currentColor", color)
    svg = svg.replace('stroke-width="2"', f'stroke-width="{stroke}"')
    tag = f"{name}_{color.lstrip('#')}_{stroke}"
    path = Path(tempfile.gettempdir()) / f"torchcad_{tag}.svg"
    path.write_text(svg)
    return path.as_posix()


def _qss(dark: bool) -> str:
    t = _TOKENS[dark]
    return f"""
QWidget {{ color: {t["text"]}; }}
QMainWindow, QDialog, QDockWidget, QStatusBar {{ background: {t["bg"]}; }}
QToolBar {{ background: {t["bg"]}; border: 0; spacing: 4px; padding: 4px 6px 4px 12px; }}
QTabWidget::tab-bar {{ left: 8px; }}
QTabWidget::pane {{ border: 0; border-top: 1px solid {t["border"]}; }}
QTabBar::tab {{ background: transparent; color: {t["muted"]}; padding: 8px 16px;
    font-size: 14px;
    border: 0; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {t["text"]}; border-bottom: 2px solid {BRAND}; }}
QTabBar::tab:hover {{ color: {t["text"]}; }}
QPushButton, QToolButton {{ background: {t["panel"]}; border: 1px solid {t["border"]};
    border-radius: 6px; padding: 4px 10px; }}
QToolButton {{ border-color: transparent; background: transparent; padding: 3px 8px;
    font-size: 12px; }}
QPushButton:hover, QToolButton:hover {{ background: {t["hover"]}; }}
QPushButton:checked, QToolButton:checked {{ background: {t["checked"]};
    border-color: {BRAND}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t["muted"]}; }}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QTreeView {{
    background: {t["panel"]}; border: 1px solid {t["border"]}; border-radius: 6px;
    padding: 3px 6px; selection-background-color: {BRAND}; }}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {BRAND}; }}
QComboBox {{ padding: 3px 26px 3px 8px; combobox-popup: 0; }}
QComboBox:hover {{ border-color: {t["muted"]}; }}
QComboBox#compactCombo {{ padding: 0 22px 0 6px; min-height: 16px; font-size: 11px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right;
    width: 22px; border: 0; }}
QComboBox::down-arrow {{ image: url({_svg_url("chevron-down", t["muted"])}); width: 14px; height: 14px; }}
QComboBoxPrivateContainer {{ background: transparent; border: 0; }}
QComboBox QAbstractItemView {{ background: {t["panel"]}; color: {t["text"]};
    border: 1px solid {t["border"]}; border-radius: 8px; padding: 4px; outline: 0; }}
QComboBox QAbstractItemView::item {{ padding: 4px 8px; min-height: 20px;
    color: {t["text"]}; background: transparent; border-radius: 5px; }}
QComboBox QAbstractItemView::item:hover {{ background: {t["hover"]}; }}
QComboBox QAbstractItemView::item:selected {{ background: {BRAND}; color: white; }}
QDockWidget::title {{ padding: 6px; color: {t["muted"]}; }}
QMenuBar {{ background: {t["bg"]}; }}
QMenu {{ background: {t["panel"]}; border: 1px solid {t["border"]}; }}
QMenu::item:selected {{ background: {BRAND}; color: white; }}
QSlider::groove:horizontal {{ height: 4px; background: {t["border"]}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {BRAND}; width: 14px; margin: -5px 0;
    border-radius: 7px; }}
QSplitter::handle {{ background: {t["border"]}; }}
QMainWindow::separator {{ width: 5px; height: 5px; }}
QMainWindow::separator:vertical {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
    stop:0 transparent, stop:0.39 transparent, stop:0.4 {t["border"]},
    stop:0.6 {t["border"]}, stop:0.61 transparent, stop:1 transparent); }}
QMainWindow::separator:horizontal {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
    stop:0 transparent, stop:0.39 transparent, stop:0.4 {t["border"]},
    stop:0.6 {t["border"]}, stop:0.61 transparent, stop:1 transparent); }}
QStatusBar {{ border-top: 1px solid {t["border"]}; }}
QLabel#statusInfo {{ color: {t["muted"]}; font-size: 12px; padding-left: 8px; }}
QToolBar::separator {{ background: {t["border"]}; width: 1px; margin: 10px 10px; }}
QLabel[ribbonLabel="true"] {{ color: {t["muted"]}; padding: 0 2px 0 6px; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 18px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border;
    subcontrol-position: top right; width: 16px; border: 0; margin: 2px 2px 0 0; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border;
    subcontrol-position: bottom right; width: 16px; border: 0; margin: 0 2px 2px 0; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {t["hover"]}; border-radius: 3px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({_svg_url("chevron-up", t["muted"], "2.5")}); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({_svg_url("chevron-down", t["muted"], "2.5")}); width: 10px; height: 10px; }}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{
    color: {t["muted"]}; background: {t["bg"]}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {t["muted"]};
    border-radius: 4px; background: {t["panel"]}; }}
QCheckBox::indicator:hover {{ border-color: {BRAND}; }}
QCheckBox::indicator:checked {{ background: {BRAND}; border-color: {BRAND};
    image: url({_svg_url("check", "#ffffff", "3")}); }}
QCheckBox:disabled {{ color: {t["muted"]}; }}
QProgressBar {{ background: {t["border"]}; border: 0; border-radius: 4px;
    text-align: center; color: {t["text"]}; max-height: 16px; }}
QProgressBar::chunk {{ background: {BRAND}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; border: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; border: 0; }}
QScrollBar::handle {{ background: {"#3f3f46" if dark else "#d4d4d8"}; border-radius: 3px; }}
QScrollBar::handle:hover {{ background: {t["muted"]}; }}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: 0; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QAbstractScrollArea::corner {{ background: transparent; border: 0; }}
QFrame#sweepPanel {{ background: {t["panel"]}; border: 1px solid {t["border"]};
    border-radius: 8px; }}
QToolTip {{ background: {t["panel"]}; color: {t["text"]}; border: 1px solid {t["border"]};
    padding: 4px 6px; }}
"""


_popup_filter = None  # app-wide event filter, installed once


def _install_popup_filter(app) -> None:
    """Give every dropdown popup a see-through window, so its rounded list
    shows rounded corners instead of a square window around it."""
    global _popup_filter
    from qtpy import QtCore

    if _popup_filter is not None:
        return

    class _PopupFilter(QtCore.QObject):
        def eventFilter(self, obj, event):
            if (
                event.type() == QtCore.QEvent.Type.Polish
                and obj.metaObject().className() == "QComboBoxPrivateContainer"
            ):
                obj.setWindowFlag(QtCore.Qt.WindowType.FramelessWindowHint)
                obj.setWindowFlag(QtCore.Qt.WindowType.NoDropShadowWindowHint)
                obj.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
            return False

    _popup_filter = _PopupFilter(app)
    app.installEventFilter(_popup_filter)


def apply_app_theme(app, dark: bool) -> None:
    """Apply the brand stylesheet and icon colors."""
    from qtpy import QtGui  # lazy: run_gui sets QT_API before Qt loads

    app.setStyle("Fusion")
    if sys.platform == "darwin":
        app.setFont(QtGui.QFont(".AppleSystemUIFont", 13))
    app.setStyleSheet(_qss(dark))
    _install_popup_filter(app)
    _recolor_icons(dark)


def _icon(name: str, color: str):
    """Render the SVG at 96 px so Qt downsamples it: sharp on Retina too."""
    from qtpy import QtCore, QtGui, QtSvg

    svg = (_ICON_DIR / f"{name}.svg").read_bytes()
    svg = svg.replace(b"currentColor", color.encode())
    image = QtGui.QImage(96, 96, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(image)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    QtSvg.QSvgRenderer(QtCore.QByteArray(svg)).render(painter)
    painter.end()
    return QtGui.QIcon(QtGui.QPixmap.fromImage(image))


def _recolor_icons(dark: bool) -> None:
    color = _TOKENS[dark]["text"]
    for btn in _buttons:
        name = btn.property("iconName")
        if name:
            btn.setIcon(_icon(name, color))


def ribbon_button(text: str):
    """A ribbon button with its Lucide icon above the label."""
    from qtpy import QtCore, QtWidgets

    btn = QtWidgets.QToolButton()
    btn.setText(text)
    name = _ICON_NAMES.get(text)
    style = QtCore.Qt.ToolButtonStyle
    btn.setToolButtonStyle(
        style.ToolButtonTextUnderIcon if name else style.ToolButtonTextOnly
    )
    btn.setIconSize(QtCore.QSize(16, 16))
    if name:  # set now so the ribbon's pinned height includes the icon row
        btn.setIcon(_icon(name, _TOKENS[False]["text"]))
    btn.setProperty("iconName", name)  # survives busy-text swaps ("…")
    _buttons.append(btn)
    return btn


def ribbon_label(text: str):
    """A ribbon caption: muted, trimmed, no trailing colon."""
    from qtpy import QtWidgets

    label = QtWidgets.QLabel(text.strip().rstrip(":"))
    label.setProperty("ribbonLabel", True)
    return label


def polish_ribbon(ribbon) -> None:
    """Widen fixed-width inputs by the room the styled arrows and chevrons take; give the icon buttons of each tab
    one width, that of its longest label."""
    from qtpy import QtCore, QtWidgets

    for bar in ribbon.findChildren(QtWidgets.QToolBar):
        icon_buttons = [
            btn
            for btn in bar.findChildren(QtWidgets.QToolButton)
            if btn in _buttons
            and btn.toolButtonStyle()
            == QtCore.Qt.ToolButtonStyle.ToolButtonTextUnderIcon
        ]
        if icon_buttons:
            width = max(btn.sizeHint().width() for btn in icon_buttons)
            for btn in icon_buttons:
                btn.setFixedWidth(width)

    for spin in ribbon.findChildren(QtWidgets.QAbstractSpinBox):
        if spin.minimumWidth() == spin.maximumWidth() > 0:
            spin.setFixedWidth(spin.maximumWidth() + 18)
    for combo in ribbon.findChildren(QtWidgets.QComboBox):
        if combo.minimumWidth() == combo.maximumWidth() > 0:
            combo.setFixedWidth(combo.maximumWidth() + 20)
