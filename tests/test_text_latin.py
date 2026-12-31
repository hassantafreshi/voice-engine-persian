"""Latin words inside Persian text, said with the phones of Persian."""
from __future__ import annotations

import pytest
from test_text_support import flags, phones, read, words

from pve.phonemes import is_valid
from pve.text import latin


def test_every_entry_is_in_the_alphabet() -> None:
    for table in (latin.LETTER_NAMES, latin.WORDS):
        for word, reading in table.items():
            assert is_valid(reading), word


@pytest.mark.parametrize(("typed", "sound"), [
    ("GPT", "jipiti"), ("AI", "?ey?Ay"), ("CEO", "si?i?o"), ("SMS", "?es?em?es"), ("VIP", "vi?Aypi"), ("PDF", "pidi?ef"),
])
def test_acronyms_are_spelt(typed: str, sound: str) -> None:
    assert phones(typed) == sound


@pytest.mark.parametrize(("typed", "sound"), [
    ("WhatsApp", "vAtsAp"), ("Google", "gugel"), ("Instagram", "?instAgerAm"), ("email", "?imeyl"),
    ("Telegram", "telegerAm"), ("Python", "pAyton"),
])
def test_known_words(typed: str, sound: str) -> None:
    assert phones(typed) == sound
    assert phones(typed.upper() if len(typed) > 4 else typed) == sound
    assert "W-LATIN" not in flags(typed)


@pytest.mark.parametrize("typed", ["Zarvanix", "blorp", "Kowalczyk", "x", "Ünïtarx", "naïve", "Привет", "αβ"])
def test_an_unknown_word_is_said_and_flagged(typed: str) -> None:
    for w in words(typed):
        assert w.readings and is_valid(w.readings[0].phones)
        assert not w.readings[0].hard
    assert "W-LATIN" in flags(typed)


@pytest.mark.parametrize(("typed", "said"), [
    ("example.com", "example دات com"),
    ("info@zarlio.ir", "info ات zarlio دات ir"),
    ("https://www.google.com/maps", "google دات com اسلش maps"),
])
def test_addresses(typed: str, said: str) -> None:
    assert read(typed) == said


def test_mixed_with_digits() -> None:
    assert read("GPT-4") == "GPT چهار"
    assert read("HTML5") == "HTML پنج"
    assert read("iPhone 15 Pro") == "iPhone پانزده Pro"
    assert read("کد A12") == "کد A دوازده"
