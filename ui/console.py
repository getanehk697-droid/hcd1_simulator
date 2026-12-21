"""Color-coded System Console widget for simulator and HCD1 events."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget


class SystemConsole(QWidget):
    """Displays initialization, module loading, sensor status, and error logs."""

    _LEVEL_COLORS = {
        "INFO": "#94a3b8",
        "MODULE": "#38bdf8",
        "SENSOR": "#34d399",
        "HCD1": "#a78bfa",
        "WARN": "#fbbf24",
        "ERROR": "#f87171",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        header = QHBoxLayout()
        title = QLabel("System Console")
        title.setStyleSheet("font-weight: bold; color: #e2e8f0;")
        clear_btn = QPushButton("Clear")
        clear_btn.setFixedWidth(64)
        clear_btn.clicked.connect(self.clear)
        header.addWidget(title)
        header.addStretch()
        header.addWidget(clear_btn)

        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.setFont(QFont("Consolas", 9))
        self._text.setStyleSheet(
            "background-color: #0b0f14; color: #e2e8f0; border: 1px solid #1e293b;"
        )

        layout.addLayout(header)
        layout.addWidget(self._text)

    def log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        lvl = level.upper()
        color = self._LEVEL_COLORS.get(lvl, "#cbd5e1")

        cursor = self._text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)

        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        cursor.setCharFormat(fmt)
        cursor.insertText(f"[{ts}] [{lvl:<6}] {message}\n")

        self._text.setTextCursor(cursor)
        self._text.ensureCursorVisible()

    def clear(self) -> None:
        self._text.clear()
