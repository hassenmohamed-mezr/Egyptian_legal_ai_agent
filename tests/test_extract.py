import pytest

from app.ingestion.extract import FATHATAN, Glyph, _clean, _row_text


def row(*glyphs):
    """Glyphs as (text, left, right), in any order."""
    return [Glyph(text, left, right, 0, "font") for text, left, right in glyphs]


def test_characters_are_read_by_position_not_by_stored_order():
    assert _row_text(row(("ل", 80, 90), ("ع", 100, 110), ("م", 90, 100))) == "عمل"


def test_numbers_read_left_to_right():
    digits = row(
        ("٢", 0, 5), ("٠", 5, 10), ("٢", 10, 15), ("٥", 15, 20), ("ة", 30, 35), ("ن", 35, 40), ("س", 40, 45)
    )
    assert _row_text(digits) == "سنة ٢٠٢٥"


def test_a_space_hidden_under_a_letter_does_not_split_the_word():
    word = row(("م", 10, 15), ("ا", 7, 10), (" ", 10, 14), (FATHATAN, 10, 12), ("و", 15, 20), ("ي", 20, 25))
    assert _row_text(word) == "يومًا"


def test_an_unknown_private_character_is_not_dropped_silently():
    with pytest.raises(ValueError, match="U\\+E999"):
        _clean("\ue999")


def test_the_law_is_read_without_unreadable_characters(labour_lines):
    text = "".join(line.text for line in labour_lines)
    allowed = (
        set('،.():-–٪"/, \u064b\u064d\u064f\u0651')
        | {chr(c) for c in range(0x0621, 0x064B)}
        | set("٠١٢٣٤٥٦٧٨٩")
    )
    assert set(text) <= allowed
