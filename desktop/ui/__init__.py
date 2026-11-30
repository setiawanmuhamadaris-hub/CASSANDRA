"""UI components for the CASSANDRA floating desktop application."""

from desktop.ui.chat_panel import ChatPanel
from desktop.ui.feedback_dialog import CorrectionDialog, ExperienceReviewDialog
from desktop.ui.floating_widget import FloatingWidget, WindowMode

__all__ = [
    "ChatPanel",
    "CorrectionDialog",
    "ExperienceReviewDialog",
    "FloatingWidget",
    "WindowMode",
]
