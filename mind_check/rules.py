"""Pure rules for the remember-then-recall check. No network, no framework."""

from __future__ import annotations

import re
import secrets

COLORS = [
    "amber", "azure", "coral", "crimson", "indigo", "jade", "lavender",
    "magenta", "ochre", "saffron", "scarlet", "teal", "turquoise", "violet",
]

_UUID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I
)
_COLOR = re.compile(r"\b(" + "|".join(COLORS) + r")\b", re.I)

TITLE_PREFIX = "Pipecat MIND check"
MARKER_PREFIX = "pcmind-"
TAG = "pipecat-mind-check"


def new_marker() -> str:
    return MARKER_PREFIX + secrets.token_hex(4)


def pick_color() -> str:
    return secrets.choice(COLORS)


def memory_title(marker: str) -> str:
    return f"{TITLE_PREFIX} {marker}"


def memory_content(marker: str, color: str) -> str:
    return (
        f"Test memory written by a Pipecat voice bot through MIND's REST API."
        f" Marker {marker}. The favorite color for marker {marker} is {color}."
    )


def find_color_near_marker(text: str, marker: str, window: int = 400) -> str | None:
    """Returns the first known color within `window` chars after the marker.

    Only text after the marker counts, so a color from another memory in the
    same result cannot be read as this check's answer.
    """
    if not text:
        return None
    lowered = text.lower()
    needle = marker.lower()
    start = lowered.find(needle)
    while start != -1:
        m = _COLOR.search(lowered, start, start + len(needle) + window)
        if m:
            return m.group(1).lower()
        start = lowered.find(needle, start + 1)
    return None


def extract_ids(text: str) -> list[str]:
    """UUIDs in order of first appearance, without duplicates."""
    seen: list[str] = []
    for m in _UUID.finditer(text or ""):
        v = m.group(0).lower()
        if v not in seen:
            seen.append(v)
    return seen


def id_for_marker(text: str, marker: str) -> str | None:
    """The id of the search hit that carries the marker.

    MIND search results list items with their ids. Take the id nearest before
    the marker's first mention; fall back to the first id in the text.
    """
    if not text:
        return None
    pos = text.lower().find(marker.lower())
    ids = [(m.start(), m.group(0).lower()) for m in _UUID.finditer(text)]
    if not ids:
        return None
    if pos != -1:
        before = [i for p, i in ids if p < pos]
        if before:
            return before[-1]
        after = [i for p, i in ids if p > pos]
        if after:
            return after[0]
    return ids[0][1]


def evaluate(expected: str, answer: str, mind_calls: list[str]) -> tuple[bool, str]:
    """Pass only if the reader used MIND and answered with the right color."""
    if not mind_calls:
        return False, "reader made no MIND tool calls"
    found = {m.group(1).lower() for m in _COLOR.finditer(answer or "")}
    if expected.lower() not in found:
        return False, f"reader answer does not name {expected!r}"
    if len(found) > 1:
        return False, f"reader answer names several colors: {sorted(found)}"
    return True, "reader recalled the right color from MIND"
