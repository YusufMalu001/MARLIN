"""The project's wording policy for anomaly output, as code, not convention.

Per CLAUDE.md: an anomaly score means "deserves review" - never "illegal
activity," and no code, log, report, or docstring should imply otherwise.
`FORBIDDEN_PHRASES` and `find_forbidden_phrases` are the single source of
truth both `marlin.anomaly.schemas.AnomalyRecord`'s validator and
`tests/anomaly/test_wording.py` use, so the enforced list and the tested list
can never drift apart.
"""

from __future__ import annotations

FORBIDDEN_PHRASES: tuple[str, ...] = (
    "illegal",
    "suspicious vessel",
    "dark vessel",
    "criminal",
    "smuggl",  # substring catches smuggle/smuggling/smuggler
    "wrongdoing",
    "unlawful",
)


def find_forbidden_phrases(text: str) -> list[str]:
    """Case-insensitive substring scan. Returns every forbidden phrase found
    in `text`, in the order `FORBIDDEN_PHRASES` lists them (empty if none)."""
    lowered = text.lower()
    return [phrase for phrase in FORBIDDEN_PHRASES if phrase in lowered]
