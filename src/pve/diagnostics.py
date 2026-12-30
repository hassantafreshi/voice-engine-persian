"""Diagnostic codes a pass may put on a Word, as a compiler reports warnings with a position."""
from __future__ import annotations

CODES = {
    "W-AMBIG": "several readings fit and the margin is small",
    "W-EZAFE": "it is not clear whether an ezafe belongs here",
    "W-GUESS": "unknown word: the reading is a guess",
    "W-NAME": "taken as a proper name without a known reading",
    "W-LATIN": "Latin text read letter by letter or by an approximate rule",
    "W-CONFLICT": "the lexicons disagree on this word",
    "I-SKIPPED": "not spoken: a script or a long identifier without a reading",
    "I-USER": "decided by a user dictionary or by diacritics in the text",
}
