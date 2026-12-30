"""Errors raised by EmbedGuard."""


class UnobservableTableError(ValueError):
    """A selected embedding table cannot be watched, so the guard refuses the model."""
