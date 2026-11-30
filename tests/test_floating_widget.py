"""Automated UI and lifecycle tests for CASSANDRA Milestone 1 prototype."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from desktop.main import create_app_icon, load_app_config
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.floating_widget import FloatingWidget, WindowMode


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    """Provide a single shared QApplication instance for all UI tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


@pytest.fixture
def widget(qapp: QApplication) -> Iterator[FloatingWidget]:
    """Create a fresh FloatingWidget per test and close it afterwards."""
    w = FloatingWidget(config=load_app_config())
    w.show()
    qapp.processEvents()
    yield w
    w.close()
    qapp.processEvents()


def _mouse_event(
    event_type: QEvent.Type,
    local_pos: QPoint,
    global_pos: QPoint,
    button: Qt.MouseButton,
    buttons: Qt.MouseButton,
) -> QMouseEvent:
    return QMouseEvent(
        event_type,
        QPointF(local_pos),
        QPointF(global_pos),
        button,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )


def test_window_flags_frameless_and_always_on_top(widget: FloatingWidget) -> None:
    flags = widget.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert widget.is_always_on_top is True
    assert widget.is_expanded is True


def test_toggle_compact_and_expanded_modes(
    widget: FloatingWidget, qapp: QApplication
) -> None:
    observed_modes: list[str] = []
    widget.mode_changed.connect(observed_modes.append)

    expanded_size = widget.size()
    assert expanded_size.width() == 390
    assert expanded_size.height() == 560

    widget.collapse()
    qapp.processEvents()
    assert widget.mode == WindowMode.COMPACT
    assert widget.is_compact is True
    assert widget.size().width() == 64
    assert widget.size().height() == 64

    widget.expand()
    qapp.processEvents()
    assert widget.mode == WindowMode.EXPANDED
    assert widget.is_expanded is True
    assert widget.size().width() == 390
    assert widget.size().height() == 560

    assert observed_modes == ["compact", "expanded"]


def test_toggle_always_on_top_preserves_position_and_visibility(
    widget: FloatingWidget, qapp: QApplication
) -> None:
    observed: list[bool] = []
    widget.always_on_top_changed.connect(observed.append)

    widget.move(140, 120)
    qapp.processEvents()
    pos_before = widget.pos()
    assert widget.isVisible()

    widget.set_always_on_top(False)
    qapp.processEvents()
    assert widget.is_always_on_top is False
    assert not bool(widget.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    assert widget.pos() == pos_before
    assert widget.isVisible()

    widget.toggle_always_on_top()
    qapp.processEvents()
    assert widget.is_always_on_top is True
    assert bool(widget.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    assert widget.pos() == pos_before
    assert widget.isVisible()

    assert observed == [False, True]


def test_dragging_expanded_header_moves_window(
    widget: FloatingWidget, qapp: QApplication
) -> None:
    widget.move(100, 100)
    qapp.processEvents()
    start_pos = widget.pos()

    header = widget._header
    local_start = QPoint(40, 16)
    global_start = QPoint(140, 116)
    global_end = QPoint(230, 176)

    header.mousePressEvent(
        _mouse_event(
            QEvent.Type.MouseButtonPress,
            local_start,
            global_start,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
        )
    )
    header.mouseMoveEvent(
        _mouse_event(
            QEvent.Type.MouseMove,
            local_start,
            global_end,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
        )
    )
    header.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            local_start,
            global_end,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
        )
    )
    qapp.processEvents()

    assert widget.pos() == QPoint(start_pos.x() + 90, start_pos.y() + 60)


def test_compact_bubble_drag_moves_without_expanding_and_click_expands(
    widget: FloatingWidget, qapp: QApplication
) -> None:
    widget.collapse()
    widget.move(150, 150)
    qapp.processEvents()
    assert widget.is_compact

    bubble = widget._bubble
    local_pt = QPoint(32, 32)
    global_start = QPoint(182, 182)
    global_dragged = QPoint(252, 222)

    # Drag beyond drag threshold -> must move and stay compact
    bubble.mousePressEvent(
        _mouse_event(
            QEvent.Type.MouseButtonPress,
            local_pt,
            global_start,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
        )
    )
    bubble.mouseMoveEvent(
        _mouse_event(
            QEvent.Type.MouseMove,
            local_pt,
            global_dragged,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
        )
    )
    bubble.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            local_pt,
            global_dragged,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
        )
    )
    qapp.processEvents()

    assert widget.pos() == QPoint(220, 190)
    assert widget.is_compact is True

    # Click without moving -> must expand
    bubble.mousePressEvent(
        _mouse_event(
            QEvent.Type.MouseButtonPress,
            local_pt,
            global_dragged,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
        )
    )
    bubble.mouseReleaseEvent(
        _mouse_event(
            QEvent.Type.MouseButtonRelease,
            local_pt,
            global_dragged,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
        )
    )
    qapp.processEvents()

    assert widget.is_expanded is True


def test_minimize_and_close_controls(
    widget: FloatingWidget, qapp: QApplication
) -> None:
    minimized_signals: list[bool] = []
    closed_signals: list[bool] = []
    widget.minimize_requested.connect(lambda: minimized_signals.append(True))
    widget.close_requested.connect(lambda: closed_signals.append(True))

    widget.minimize_window()
    qapp.processEvents()
    assert minimized_signals == [True]
    assert bool(widget.windowState() & Qt.WindowState.WindowMinimized)

    widget.restore_and_focus()
    qapp.processEvents()
    assert not bool(widget.windowState() & Qt.WindowState.WindowMinimized)

    closed_ok = widget.close()
    qapp.processEvents()
    assert closed_ok is True
    assert closed_signals == [True]


def test_chat_panel_states(qapp: QApplication) -> None:
    panel = ChatPanel()
    assert panel.is_loading is False
    assert panel.error_message is None
    assert panel.message_count == 0

    panel.set_loading(True, "Loading local model...")
    assert panel.is_loading is True
    assert panel.status_text == "Loading local model..."

    panel.set_loading(False)
    assert panel.is_loading is False

    panel.set_error("Sample recoverable error")
    assert panel.error_message == "Sample recoverable error"

    panel.set_error(None)
    assert panel.error_message is None

    panel.add_message("CASSANDRA", "How are you feeling today?")
    assert panel.message_count == 1


def test_config_loading_and_icon_generation(
    tmp_path: Path, qapp: QApplication
) -> None:
    cfg = load_app_config()
    assert cfg["app_name"] == "CASSANDRA"
    assert cfg["window"]["always_on_top"] is True

    # Invalid JSON falls back cleanly
    bad_file = tmp_path / "broken.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    fallback = load_app_config(bad_file)
    assert fallback["app_name"] == "CASSANDRA"

    # Partial override preserves default keys
    custom_file = tmp_path / "custom.json"
    custom_file.write_text(
        json.dumps({"window": {"initial_mode": "compact"}}), encoding="utf-8"
    )
    custom = load_app_config(custom_file)
    assert custom["window"]["initial_mode"] == "compact"
    assert custom["window"]["always_on_top"] is True

    icon = create_app_icon()
    assert not icon.isNull()
