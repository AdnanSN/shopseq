"""Event catalog: the seven discrete events of an online-shop visitor session.

Every module speaks in integer event codes (0-6). The catalog order is fixed
and is also the tie-break order when two events have the same probability.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Iterable


# @cpt-dod:cpt-shopseq-dod-generator-event-catalog:p1
class Event(IntEnum):
    """Event codes, in catalog order. ``LEAVE`` is terminal."""

    HOME = 0
    SEARCH = 1
    VIEW = 2
    ADD_TO_CART = 3
    CART = 4
    CHECKOUT = 5
    LEAVE = 6


EVENT_NAMES: tuple[str, ...] = (
    "home",
    "search",
    "view",
    "add_to_cart",
    "cart",
    "checkout",
    "leave",
)

EVENT_DESCRIPTIONS: dict[str, str] = {
    "home": "Opens the shop's home page.",
    "search": "Submits a search query and sees the results list.",
    "view": "Opens a product detail page.",
    "add_to_cart": "Adds the product being viewed to the shopping cart.",
    "cart": "Opens the shopping cart to review its contents.",
    "checkout": "Completes checkout and places an order.",
    "leave": "Leaves the site; the session ends.",
}

N_EVENTS: int = len(EVENT_NAMES)
LEAVE: int = int(Event.LEAVE)
_CODE_BY_NAME: dict[str, int] = {name: code for code, name in enumerate(EVENT_NAMES)}


def valid_names() -> str:
    """Comma-separated list of the valid event names, for error messages."""
    return ", ".join(EVENT_NAMES)


def encode_one(name: str) -> int:
    """Return the code of one event name; raise ``ValueError`` for unknown names."""
    key = name.strip().lower()
    if key not in _CODE_BY_NAME:
        raise ValueError(f"unknown event {name!r}; valid events are: {valid_names()}")
    return _CODE_BY_NAME[key]


def encode(names: Iterable[str]) -> list[int]:
    """Encode event names into codes."""
    return [encode_one(name) for name in names]


def decode(codes: Iterable[int]) -> list[str]:
    """Decode event codes into names."""
    out = []
    for code in codes:
        code = int(code)
        if not 0 <= code < N_EVENTS:
            raise ValueError(f"unknown event code {code}; codes run from 0 to {N_EVENTS - 1}")
        out.append(EVENT_NAMES[code])
    return out


def parse_event_list(text: str) -> list[int]:
    """Parse a comma- or space-separated list such as ``"search,view"`` into codes."""
    parts = [part for part in text.replace(",", " ").split() if part]
    if not parts:
        raise ValueError(f"no events given; valid events are: {valid_names()}")
    return encode(parts)
