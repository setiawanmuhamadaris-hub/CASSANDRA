"""Non-blocking GUI & background QThread inference tests for CASSANDRA."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, Iterator, Optional

import pytest
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from core.inference import InferenceOOMError, InferenceResult
from core.safety import RiskLevel, SafetyAction
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


class _StubLoader:
    model_id = "Qwen/Qwen3-0.6B"
    device = "cuda:0"
    dtype_name = "float16"

    def __init__(self) -> None:
        self.is_loaded = False
        self.unload_calls = 0

    def load(self) -> tuple[Any, Any]:
        self.is_loaded = True
        return object(), object()

    def unload(self) -> None:
        self.is_loaded = False
        self.unload_calls += 1


class _StubEngine:
    def __init__(
        self,
        delay_s: float = 0.08,
        reply_text: str = "Halo, terima kasih sudah berbagi.",
        raise_exc: Optional[Exception] = None,
        fail_on_calls: Optional[set[int]] = None,
    ) -> None:
        self.model_loader = _StubLoader()
        self._delay_s = delay_s
        self._reply_text = reply_text
        self._raise_exc = raise_exc
        self._fail_on_calls = set(fail_on_calls or set())
        self.worker_thread_id: Optional[int] = None
        self.thread_ids: list[int] = []
        self.history_lengths: list[int] = []
        self.call_count: int = 0

    def generate_reply(
        self,
        user_message: str,
        history: Any = None,
        status_callback: Any = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> InferenceResult:
        _ = user_message
        self.call_count += 1
        tid = threading.get_ident()
        self.worker_thread_id = tid
        self.thread_ids.append(tid)
        self.history_lengths.append(len(history) if isinstance(history, list) else 0)
        if status_callback:
            status_callback("Menyusun respons lokal...")
        steps = max(1, int(self._delay_s / 0.01))
        for _ in range(steps):
            if cancel_event is not None and cancel_event.is_set():
                from core.inference import InferenceCancelledError

                raise InferenceCancelledError("cancelled")
            time.sleep(0.01)

        if self._raise_exc is not None and (
            not self._fail_on_calls or self.call_count in self._fail_on_calls
        ):
            raise self._raise_exc

        self.model_loader.is_loaded = True
        return InferenceResult(
            response_text=f"{self._reply_text} (#{self.call_count})",
            latency_ms=self._delay_s * 1000.0,
            prompt_tokens=42 + self.call_count * 10,
            generated_tokens=12,
            peak_vram_mb=1350.0,
            used_model=True,
            safety_action=SafetyAction.ALLOW,
            risk_level=RiskLevel.NONE,
            thinking_disabled=True,
            model_id="Qwen/Qwen3-0.6B",
            device="cuda:0",
            dtype="float16",
        )


def _wait_for(condition: Any, qapp: QApplication, timeout_ms: int = 3000) -> bool:
    deadline = time.perf_counter() + (timeout_ms / 1000.0)
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def test_non_blocking_submission_worker_delivery_and_ui_responsiveness(
    qapp: QApplication,
) -> None:
    panel = ChatPanel()
    panel.show()
    engine = _StubEngine(delay_s=0.18, reply_text="Aku mendengarkan ceritamu.")
    controller = ChatSessionController(chat_panel=panel, engine=engine)

    gui_thread_id = threading.get_ident()
    received: list[InferenceResult] = []
    controller.turn_completed.connect(received.append)

    # Verify Enter submits and UI enters loading state without freezing GUI timer
    panel.set_input_text("Hari ini cukup padat tapi aku masih bertahan.")
    ticks = {"count": 0}
    pulse_timer = QTimer()
    pulse_timer.setInterval(20)
    pulse_timer.timeout.connect(lambda: ticks.__setitem__("count", ticks["count"] + 1))
    pulse_timer.start()

    assert panel.submit_current_input() is True
    assert panel.is_loading is True
    assert panel.input_enabled is False
    assert panel.message_count == 1  # user bubble added immediately

    done = _wait_for(lambda: len(received) == 1, qapp, timeout_ms=3000)
    pulse_timer.stop()

    assert done is True
    assert engine.worker_thread_id is not None
    assert engine.worker_thread_id != gui_thread_id
    assert ticks["count"] >= 2  # GUI event loop stayed responsive during inference!
    assert panel.is_loading is False
    assert panel.input_enabled is True
    assert panel.message_count == 2  # user + assistant bubbles
    assert len(panel.get_history()) == 2

    controller.shutdown(unload_model=True)
    assert engine.model_loader.unload_calls == 1
    panel.close()


def test_shift_enter_inserts_newline_and_enter_submits(qapp: QApplication) -> None:
    panel = ChatPanel()
    submitted: list[str] = []
    panel.message_submitted.connect(lambda msg, _hist: submitted.append(msg))

    panel.set_input_text("Baris satu")
    cursor = panel._input_field.textCursor()
    cursor.movePosition(cursor.MoveOperation.End)
    panel._input_field.setTextCursor(cursor)

    shift_enter = QKeyEvent(
        QKeyEvent.Type.KeyPress,
        Qt.Key.Key_Return,
        Qt.KeyboardModifier.ShiftModifier,
        "\n",
    )
    panel._input_field.keyPressEvent(shift_enter)
    assert submitted == []
    assert "\n" in panel._input_field.toPlainText()

    plain_enter = QKeyEvent(
        QKeyEvent.Type.KeyPress,
        Qt.Key.Key_Return,
        Qt.KeyboardModifier.NoModifier,
        "\r",
    )
    panel._input_field.keyPressEvent(plain_enter)
    assert submitted == ["Baris satu"]
    panel.close()


def test_worker_error_displays_banner_and_reenables_input(
    qapp: QApplication,
) -> None:
    panel = ChatPanel()
    engine = _StubEngine(
        delay_s=0.05,
        raise_exc=InferenceOOMError("VRAM penuh saat menyusun respons."),
    )
    controller = ChatSessionController(chat_panel=panel, engine=engine)
    errors: list[str] = []
    controller.turn_failed.connect(errors.append)

    panel.submit_text("Coba tes error OOM.")
    assert _wait_for(lambda: len(errors) == 1, qapp, timeout_ms=2000) is True
    assert panel.is_loading is False
    assert panel.input_enabled is True
    assert panel.error_message == "VRAM penuh saat menyusun respons."
    # Failed user turn rolled back from model history so retries don't duplicate
    assert panel.get_history() == []

    controller.shutdown(unload_model=True)
    panel.close()


def test_safe_shutdown_while_worker_active(qapp: QApplication) -> None:
    panel = ChatPanel()
    engine = _StubEngine(delay_s=0.6)
    controller = ChatSessionController(chat_panel=panel, engine=engine)

    panel.submit_text("Pesan panjang saat aplikasi ditutup.")
    qapp.processEvents()
    time.sleep(0.03)

    # Closing while worker is active must cancel and shut down cleanly without hanging
    controller.shutdown(timeout_ms=3000, unload_model=True)
    assert not controller.worker_thread.isRunning()
    assert engine.model_loader.unload_calls == 1
    panel.close()


def test_multiturn_ten_consecutive_messages_reuse_single_worker_thread(
    qapp: QApplication,
) -> None:
    """M4.1 regression: 10 consecutive turns run cleanly on one Python worker thread."""
    panel = ChatPanel()
    engine = _StubEngine(delay_s=0.01, reply_text="Respons multi-turn stabil")
    controller = ChatSessionController(chat_panel=panel, engine=engine)

    gui_thread_id = threading.get_ident()
    received: list[InferenceResult] = []
    failed: list[str] = []
    controller.turn_completed.connect(received.append)
    controller.turn_failed.connect(failed.append)

    for idx in range(1, 11):
        assert panel.submit_text(f"Pesan uji kestabilan ke-{idx}") is True
        assert _wait_for(lambda n=idx: len(received) == n, qapp, timeout_ms=2000) is True
        assert controller.worker_thread.isRunning() is True
        assert panel.input_enabled is True
        assert panel.is_loading is False

    assert failed == []
    assert engine.call_count == 10
    assert len(set(engine.thread_ids)) == 1
    assert engine.thread_ids[0] != gui_thread_id
    assert engine.history_lengths == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    assert len(panel.get_history()) == 20

    controller.shutdown(timeout_ms=3000, unload_model=True)
    assert not controller.worker_thread.isRunning()
    panel.close()


def test_error_recovery_and_unload_reload_cycle_in_same_session(
    qapp: QApplication,
) -> None:
    """M4.1 regression: transient error keeps app usable, then unload/reload succeeds."""
    panel = ChatPanel()
    engine = _StubEngine(
        delay_s=0.01,
        reply_text="Respons pemulihan",
        raise_exc=RuntimeError("Simulasi kegagalan sementara"),
        fail_on_calls={2},
    )
    controller = ChatSessionController(chat_panel=panel, engine=engine)

    received: list[InferenceResult] = []
    failed: list[str] = []
    controller.turn_completed.connect(received.append)
    controller.turn_failed.connect(failed.append)

    # Turn 1 succeeds
    assert panel.submit_text("Pesan pertama normal.") is True
    assert _wait_for(lambda: len(received) == 1, qapp, timeout_ms=2000) is True
    assert engine.model_loader.is_loaded is True
    assert len(panel.get_history()) == 2

    # Turn 2 triggers simulated error — worker stays alive, input re-enabled, turn rolled back
    assert panel.submit_text("Pesan kedua memicu error.") is True
    assert _wait_for(lambda: len(failed) == 1, qapp, timeout_ms=2000) is True
    assert controller.worker_thread.isRunning() is True
    assert panel.input_enabled is True
    assert panel.is_loading is False
    assert panel.error_message is not None
    assert "Simulasi kegagalan sementara" in panel.error_message
    assert len(panel.get_history()) == 2

    # Turn 3 recovers cleanly in the same session
    assert panel.submit_text("Pesan ketiga setelah pemulihan.") is True
    assert _wait_for(lambda: len(received) == 2, qapp, timeout_ms=2000) is True
    assert len(panel.get_history()) == 4

    # Explicit unload frees model cleanly
    controller.request_unload()
    assert _wait_for(lambda: not controller.is_busy, qapp, timeout_ms=2000) is True
    assert engine.model_loader.is_loaded is False
    assert engine.model_loader.unload_calls == 1
    assert panel.is_loading is False

    # Turn 4 reloads model and generates cleanly
    assert panel.submit_text("Pesan keempat setelah reload.") is True
    assert _wait_for(lambda: len(received) == 3, qapp, timeout_ms=2000) is True
    assert engine.model_loader.is_loaded is True
    assert len(panel.get_history()) == 6

    controller.shutdown(timeout_ms=3000, unload_model=True)
    assert not controller.worker_thread.isRunning()
    assert engine.model_loader.unload_calls == 2
    panel.close()
