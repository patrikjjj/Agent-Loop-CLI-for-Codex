import os
import re
from datetime import datetime, timedelta, timezone

from .errors import InvalidTimespanError


def run_search(within: str | None) -> str:
    """Find files modified more recently than a given time window."""
    if not within:
        # Default to 1 day.
        delta = timedelta(days=1)
    else:
        try:
            count, unit = parse_within(within)
        except ValueError as exc:
            raise InvalidTimespanError(within) from exc

        if unit == "d":
            delta = timedelta(days=count)
        elif unit == "w":
            delta = timedelta(weeks=count)
        elif unit == "m":
            # Estimate months as 30 days.
            delta = timedelta(days=30 * count)
        elif unit == "y":
            # Estimate years as 365 days.
            delta = timedelta(days=365 * count)

    now = datetime.now(timezone.utc)
    cutoff = now - delta
    matches = []
    for root, _, files in os.walk("."):
        for file in files:
            path = os.path.join(root, file)
            stat = os.stat(path)
            mtime = datetime.fromtimestamp(stat.st_mtime, timezone.utc)
            if mtime > cutoff:
                matches.append(path)
    return "\n".join(matches)


def parse_within(within: str) -> tuple[int, str]:
    """Parse a "within" timespan string like "1d" or "2w"."""
    match = re.match(r"(\d+)([dwmy])", within)
    if not match:
        raise ValueError(f"Invalid timespan: {within}")
    return int(match.group(1)), match.group(2)

