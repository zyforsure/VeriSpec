"""Invariant-preserving semantic query matching for VeriSpec.

Enforces physical instance soundness I(q) = (Color, Spatial, Landmark, Size):
recovers safe lexical rewordings (e.g., "alphabet soup can" vs "can of
alphabet soup") while strictly blocking cross-instance aliasing across
color, spatial/ordinal, landmark/surface, and size modifiers (e.g., "black
bowl" vs "akita black bowl on table" vs "black bowl on top of cabinet").
"""

from __future__ import annotations

import re

TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset({
    "the", "a", "an", "of", "on", "in", "at", "to", "with", "and", "for",
    "from", "that", "this", "its", "by", "into", "onto",
})

COLOR_WORDS = frozenset({
    "red", "blue", "pink", "green", "yellow", "orange", "black", "white",
    "brown", "purple", "silver", "golden", "gray", "grey", "striped",
    "speckled", "checkered", "polka", "wooden", "wood", "metal", "metallic",
    "porcelain", "ceramic", "glass", "plastic", "tan", "beige",
})

SPATIAL_WORDS = frozenset({
    "left", "right", "top", "bottom", "upper", "lower", "middle", "center",
    "front", "back", "rear", "near", "nearest", "far", "farthest",
    "first", "second", "third", "inner", "outer", "leftmost", "rightmost",
    "next", "between", "beside", "under", "above", "below", "inside",
})

# Landmarks, receptacles, surfaces, and part nouns whose presence/absence
# distinguishes distinct physical instances in tabletop scenes.
LANDMARK_WORDS = frozenset({
    "table", "cabinet", "stove", "drawer", "plate", "basket", "box",
    "ramekin", "rack", "caddy", "microwave", "shelf", "counter", "desk",
    "tray", "sink", "bin", "crate", "mat", "coaster", "stand", "oven",
    "bowl", "mug", "cup", "pot", "pan", "bottle", "book", "cookie",
    "cookies", "rim", "handle", "knob", "button", "lid", "door",
    "wine", "ketchup", "butter", "cheese", "sauce", "soup", "juice",
    "milk", "cream", "moka", "teapot", "pitcher", "caddy",
})

SIZE_WORDS = frozenset({
    "small", "large", "big", "tiny", "tall", "short", "mini",
})

DEFAULT_THRESHOLD = 0.40


def raw_tokens(text: str) -> set[str]:
    return set(TOKEN.findall(str(text).lower()))


def content_tokens(text: str) -> set[str]:
    return raw_tokens(text) - STOPWORDS


def semantic_equal(
    a: str | None,
    b: str | None,
    threshold: float = DEFAULT_THRESHOLD,
    guard_mode: str = "attribute",
) -> bool:
    """Return True iff queries a and b preserve physical invariants under guard_mode."""
    if not a or not b:
        return False
    ra, rb = raw_tokens(a), raw_tokens(b)
    ta, tb = ra - STOPWORDS, rb - STOPWORDS
    if not ta or not tb:
        return False
    if guard_mode == "attribute":
        if (ra & COLOR_WORDS) != (rb & COLOR_WORDS):
            return False
        if (ra & SPATIAL_WORDS) != (rb & SPATIAL_WORDS):
            return False
        if (ra & LANDMARK_WORDS) != (rb & LANDMARK_WORDS):
            return False
        if (ra & SIZE_WORDS) != (rb & SIZE_WORDS):
            return False
    elif guard_mode == "color":
        if (ra & COLOR_WORDS) != (rb & COLOR_WORDS):
            return False
    union = ta | tb
    if not union:
        return False
    return (len(ta & tb) / len(union)) >= threshold
