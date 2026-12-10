# The following file was generated with the assistance of Claude (version Fable 5, Anthropic, 2026).
# Errors raised while loading or serving MeSquare models.

"""Errors raised while loading or serving MeSquare models."""


class MeSquareError(Exception):
    """Base error for MeSquareMLEngine."""


class IngestError(MeSquareError):
    """Raised when a dataset cannot be loaded, transformed, or verified."""
