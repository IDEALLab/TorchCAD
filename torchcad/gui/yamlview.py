"""YAML editor panel for the left dock of the GUI.

:class:`YamlTextView` is an editable working buffer with classical dirty/save
semantics (it tracks an on-disk baseline and reports when they diverge); the
host wires live remeshing, save, and the unsaved-changes guard.
:class:`YamlPanel` adds a small header whose label gains a ``*`` while the
buffer is dirty.

Imports ``qtpy`` (provided by pyvistaqt), which binds to the installed Qt (here
PySide6).
"""

from __future__ import annotations

import re
from typing import ClassVar

from qtpy import QtGui, QtWidgets


class YamlHighlighter(QtGui.QSyntaxHighlighter):
    """Line-based YAML syntax highlighter for the editor buffer.

    Colors keys, quoted strings, numbers, booleans/null, ``$param`` references,
    and comments with a VS Code / Cursor-like palette. The palette adapts to the
    OS light/dark appearance via :meth:`set_dark`, so tokens stay legible against
    the themed editor background. Highlighting is per line (no multi-line scalar
    tracking), which suits these flat CAD programs.
    """

    # (token, compiled regex, capture group to color) — applied in order, so a
    # later rule overrides an earlier one on overlap (e.g. comments win).
    _PATTERNS = (
        ("key", re.compile(r"^\s*(?:-\s+)?([\w.\-]+)\s*:"), 1),
        ("variable", re.compile(r"\$[\w]+"), 0),
        (
            "number",
            re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])"),
            0,
        ),
        (
            "keyword",
            re.compile(r"\b(?:true|false|null|yes|no|on|off|~)\b", re.IGNORECASE),
            0,
        ),
        ("string", re.compile(r'"[^"]*"'), 0),
        ("string", re.compile(r"'[^']*'"), 0),
        ("comment", re.compile(r"(?:^|\s)(#.*)$"), 1),
    )

    _LIGHT: ClassVar[str, str] = {
        "key": "#0451A5",
        "string": "#A31515",
        "number": "#098658",
        "keyword": "#AF00DB",
        "variable": "#267F99",
        "comment": "#008000",
    }
    _DARK: ClassVar[str, str] = {
        "key": "#9CDCFE",
        "string": "#CE9178",
        "number": "#B5CEA8",
        "keyword": "#C586C0",
        "variable": "#4EC9B0",
        "comment": "#6A9955",
    }

    def __init__(self, document) -> None:
        super().__init__(document)
        self._dark = False
        self._formats: dict[str, QtGui.QTextCharFormat] = {}
        self._build_formats()

    def set_dark(self, dark: bool) -> None:
        """Swap to the light/dark palette and re-highlight if it changed."""
        if dark == self._dark:
            return
        self._dark = dark
        self._build_formats()
        self.rehighlight()

    def _build_formats(self) -> None:
        palette = self._DARK if self._dark else self._LIGHT
        self._formats = {}
        for token, color in palette.items():
            fmt = QtGui.QTextCharFormat()
            fmt.setForeground(QtGui.QColor(color))
            if token == "comment":
                fmt.setFontItalic(True)
            self._formats[token] = fmt

    def highlightBlock(self, text: str) -> None:
        for token, pattern, group in self._PATTERNS:
            fmt = self._formats[token]
            for match in pattern.finditer(text):
                start, end = match.start(group), match.end(group)
                if start >= 0:
                    self.setFormat(start, end - start, fmt)


class YamlTextView(QtWidgets.QPlainTextEdit):
    """Editable buffer over the active YAML file's raw text.

    Shows the file bytes verbatim (comments and formatting preserved) so it is a
    faithful view of the program, and lets the user edit them. It
    tracks an on-disk *baseline*: :meth:`is_dirty` reports whether the buffer has
    diverged from the last loaded/saved text. Programmatic loads via
    :meth:`set_text` reset the baseline (and never fire ``textChanged``), so only
    genuine user edits mark the buffer dirty or trigger a live remesh.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setReadOnly(True)  # editable once a file is open (set_editable)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        font_db = QtGui.QFontDatabase
        fixed = getattr(font_db, "FixedFont", None)
        if fixed is None:  # PySide6 builds with scoped-only enums
            fixed = font_db.SystemFont.FixedFont
        self.setFont(font_db.systemFont(fixed))
        self._baseline = ""
        self._highlighter = YamlHighlighter(self.document())

    def set_dark(self, dark: bool) -> None:
        """Switch the syntax-highlight palette to match the OS appearance."""
        self._highlighter.set_dark(dark)

    def set_text(self, raw: str) -> None:
        """Load ``raw`` as the new clean baseline (no ``textChanged`` emitted)."""
        blocked = self.blockSignals(True)
        self.setPlainText(raw)
        self.blockSignals(blocked)
        self._baseline = raw

    def text(self) -> str:
        """Current buffer contents."""
        return self.toPlainText()

    def is_dirty(self) -> bool:
        """True when the buffer differs from the on-disk baseline."""
        return self.toPlainText() != self._baseline

    def mark_clean(self) -> None:
        """Adopt the current buffer as the baseline (after a save)."""
        self._baseline = self.toPlainText()

    def baseline(self) -> str:
        """The on-disk text the buffer was last loaded from / saved to."""
        return self._baseline


class YamlPanel(QtWidgets.QWidget):
    """Left-dock contents: a "YAML" header over the editable buffer.

    The header gains a ``*`` while the buffer is dirty.
    """

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._header = QtWidgets.QLabel("YAML")
        self._header.setContentsMargins(4, 2, 4, 2)
        self._text_view = YamlTextView()
        layout.addWidget(self._header)
        layout.addWidget(self._text_view)

    def set_yaml_text(self, raw_text: str) -> None:
        """Load ``raw_text`` into the editor as a clean baseline."""
        self._text_view.set_text(raw_text)
        self.update_dirty_marker()

    def edit_text(self, raw_text: str) -> None:
        """Replace the buffer as one undoable edit: dirty marker and live remesh as for typing."""
        cursor = self._text_view.textCursor()
        cursor.select(QtGui.QTextCursor.SelectionType.Document)
        cursor.insertText(raw_text)

    def yaml_text(self) -> str:
        """Current editor buffer contents."""
        return self._text_view.text()

    def is_dirty(self) -> bool:
        """True when the editor buffer differs from the on-disk baseline."""
        return self._text_view.is_dirty()

    def mark_clean(self) -> None:
        """Adopt the current buffer as the baseline and clear the marker."""
        self._text_view.mark_clean()
        self.update_dirty_marker()

    def baseline_text(self) -> str:
        """The disk text the buffer was last loaded from / saved to."""
        return self._text_view.baseline()

    def set_editable(self, on: bool) -> None:
        """Enable editing of the YAML buffer (off while no file is open)."""
        self._text_view.setReadOnly(not on)

    def set_dark(self, dark: bool) -> None:
        """Match the YAML syntax-highlight palette to the OS appearance."""
        self._text_view.set_dark(dark)

    def update_dirty_marker(self) -> None:
        """Sync the header's ``*`` to the current dirty state."""
        self._header.setText("YAML *" if self._text_view.is_dirty() else "YAML")

    def select_lines(self, first: int, last: int) -> None:
        """Select lines first..last (0-based, inclusive), scroll them into view and focus the editor."""
        document = self._text_view.document()
        end = document.findBlockByNumber(last)
        cursor = QtGui.QTextCursor(document.findBlockByNumber(first))
        cursor.setPosition(
            end.position() + end.length() - 1, QtGui.QTextCursor.MoveMode.KeepAnchor
        )
        self._text_view.setTextCursor(cursor)
        self._text_view.centerCursor()
        self._text_view.setFocus()

    def connect_text_changed(self, slot) -> None:
        """Run ``slot`` on every user edit to the YAML buffer."""
        self._text_view.textChanged.connect(slot)


def _number(value: float) -> str:
    """value as YAML text that reads back as the same float: 15 significant digits when they suffice (0.3, 2), else
    the shortest exact form (a solved touch can hinge on the last digits)."""
    text = f"{value:.15g}"
    if float(text) != value:
        text = repr(float(value))
    mantissa, e, exponent = text.partition("e")
    # YAML 1.1 reads 1e-17 as a string, 1.0e-17 as a float
    if e and "." not in mantissa:
        text = f"{mantissa}.0e{exponent}"
    return text


def set_param_values(text: str, values: dict[str, float]) -> str:
    """``text`` with the top-level ``params:`` entries in ``values`` set to new numbers.

    Rewrites only the value of each ``name: value`` line (comments and layout kept).
    Raises ValueError for a name that is not a scalar entry of the params block.
    """
    lines = text.splitlines(keepends=True)
    missing = set(values)
    in_params = False
    for i, line in enumerate(lines):
        if line.strip() and not line[0].isspace():
            in_params = line.startswith("params:")
            continue
        match = re.match(r"(\s+)(\w+)(\s*:\s*)([-+.\deE]+)(.*)", line, re.DOTALL)
        if in_params and match and match.group(2) in values:
            indent, name, colon, _, rest = match.groups()
            lines[i] = f"{indent}{name}{colon}{_number(values[name])}{rest}"
            missing.discard(name)
    if missing:
        raise ValueError(f"Not scalar entries of params: {sorted(missing)}")
    return "".join(lines)
