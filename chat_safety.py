"""Helpers for safely rendering untrusted chat content."""

from html import escape


def escape_chat_text(value: str) -> str:
    """Escape chat text before embedding it in an HTML-enabled renderer."""
    return escape(value, quote=True)
