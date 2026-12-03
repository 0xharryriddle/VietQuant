"""The one error type the app's API raises on purpose."""

from __future__ import annotations

__all__ = ["ApiError"]


class ApiError(Exception):
    """An expected failure with a fixed, client-safe message.

    ``field`` names the configuration field the message is about (such as ``"expression"``), so
    the page can show the message under that field.  ``details`` carries structured, JSON-safe
    extras (such as suggested questions) that the page can render in the user's language."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        field: str | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.field = status, code, message, field
        self.details = details
