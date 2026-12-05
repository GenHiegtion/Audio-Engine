"""Ops console for the Modal deployment: warm the Audio Engine GPU on demand and watch its state.

``console`` holds the logic, ``web`` the FastAPI app and page. Neither imports Modal, so both
run and are tested anywhere; ``modal_console`` connects them to the deployed app.
"""

from audio_console.console import BackendError, Console, ConsoleError, ScalingBackend
from audio_console.web import create_console_app

__all__ = ["BackendError", "Console", "ConsoleError", "ScalingBackend", "create_console_app"]
