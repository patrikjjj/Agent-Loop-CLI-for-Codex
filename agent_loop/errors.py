class ReviewError(Exception):
    """Base exception for review-related failures."""


class FileLoadError(ReviewError):
    """Raised when review input cannot be loaded as text."""


class ProviderError(ReviewError):
    """Raised when a provider request fails."""


class PartialResultsError(ReviewError):
    """Raised when a multi-model request partially succeeds before failing."""

    def __init__(self, message: str, *, results: list[dict], failures: list[str]) -> None:
        super().__init__(message)
        self.results = results
        self.failures = failures


class InvalidTimespanError(ReviewError):
    """Raised when a given timespan is invalid."""

    def __init__(self, timespan: str) -> None:
        super().__init__(
            f"Invalid timespan: {timespan!r}. Must be a number followed by d, w, m, or y."
        )
