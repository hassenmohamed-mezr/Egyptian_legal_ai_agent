"""Read the lines of a law from a PDF.

Arabic PDFs often store characters in the order they were drawn, with numbers reversed and marks under private
codes. So the stored order is ignored: every character is placed by its position on the page.
"""

import ctypes
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

TATWEEL = "\u0640"
FATHATAN, DAMMA, SHADDA = "\u064b", "\u064f", "\u0651"

# The "Simplified Arabic" font keeps its marks under private codes. Each was checked against the printed page.
PRIVATE_MARKS = {"\ue821": DAMMA, "\ue823": FATHATAN, "\ue825": SHADDA}
MARKS = {chr(c) for c in range(0x064B, 0x0653)}
PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩")
NUMBER = re.compile(r"[0-9٠-٩]+(?:[.,٫٬][0-9٠-٩]+)*")


@dataclass(frozen=True)
class Glyph:
    text: str
    left: float
    right: float
    baseline: float
    font: str


@dataclass(frozen=True)
class Line:
    text: str
    page: int  # position in the file, from 1
    left: float
    right: float
    baseline: float  # from the bottom of the page
    font: str  # the font of most of the line


def read_pdf(path: Path) -> list[Line]:
    document = pdfium.PdfDocument(path)
    try:
        return [
            line for number in range(len(document)) for line in _lines(_glyphs(document[number]), number + 1)
        ]
    finally:
        document.close()


def _glyphs(page) -> list[Glyph]:
    textpage = page.get_textpage()
    glyphs: list[Glyph] = []
    box = pdfium_c.FS_RECTF()
    x, y = ctypes.c_double(), ctypes.c_double()
    name, flags = ctypes.create_string_buffer(128), ctypes.c_int()
    for index in range(textpage.count_chars()):
        if pdfium_c.FPDFText_IsGenerated(textpage, index) == 1:
            continue  # a space or line break that PDFium guessed
        pdfium_c.FPDFText_GetLooseCharBox(textpage, index, box)
        pdfium_c.FPDFText_GetCharOrigin(textpage, index, x, y)
        pdfium_c.FPDFText_GetFontInfo(textpage, index, name, len(name), flags)
        text = _clean(chr(pdfium_c.FPDFText_GetUnicode(textpage, index)))
        if text in MARKS and box.right - box.left < 0.1:
            continue  # stored but not drawn
        if text:
            font = name.value.decode("ascii", "replace").split("+")[-1]
            glyphs.append(Glyph(text, box.left, box.right, y.value, font))
    return glyphs


def _clean(char: str) -> str:
    char = PRIVATE_MARKS.get(char, char)
    if char == "\u00a0":
        return " "
    if "\ufe70" <= char <= "\ufe7f":
        # A mark drawn on its own. Its standard form starts with a space or tatweel.
        return unicodedata.normalize("NFKC", char).lstrip(" " + TATWEEL)
    if char != " " and (char.isspace() or unicodedata.category(char).startswith("C")):
        if unicodedata.category(char) == "Co":
            raise ValueError(f"Unknown private character U+{ord(char):04X}: add it to PRIVATE_MARKS")
        return ""
    return unicodedata.normalize("NFKC", char).replace("ی", "ي").replace("ک", "ك").translate(PERSIAN_DIGITS)


def _lines(glyphs: list[Glyph], page: int) -> list[Line]:
    rows: list[list[Glyph]] = []
    for glyph in sorted(glyphs, key=lambda g: -g.baseline):
        if rows and abs(rows[-1][0].baseline - glyph.baseline) < 3:
            rows[-1].append(glyph)
        else:
            rows.append([glyph])
    lines = []
    for row in rows:
        visible = [g for g in row if g.text != " "]
        if not visible:
            continue
        fonts = [g.font for g in visible]
        lines.append(
            Line(
                text=_row_text(row),
                page=page,
                left=min(g.left for g in visible),
                right=max(g.right for g in visible),
                baseline=row[0].baseline,
                font=max(set(fonts), key=fonts.count),
            )
        )
    return lines


def _row_text(row: list[Glyph]) -> str:
    letters = sorted((g for g in row if g.text != " " and g.text not in MARKS), key=lambda g: -g.right)
    marks = [g for g in row if g.text in MARKS]
    spaces = [g for g in row if g.text == " "]

    # A mark belongs to the letter it is drawn over.
    marks_of: dict[int, str] = {}
    for mark in marks:
        owner = max(range(len(letters)), key=lambda i: _overlap(letters[i], mark))
        marks_of[owner] = marks_of.get(owner, "") + mark.text

    parts = []
    for i, letter in enumerate(letters):
        if i and _has_space(letters[i - 1], letter, spaces):
            parts.append(" ")
        parts.append(letter.text + marks_of.get(i, ""))
    text = "".join(parts).replace(TATWEEL, "")
    return NUMBER.sub(lambda m: m.group()[::-1], text).strip()


def _overlap(a: Glyph, b: Glyph) -> float:
    return min(a.right, b.right) - max(a.left, b.left)


def _has_space(before: Glyph, after: Glyph, spaces: list[Glyph]) -> bool:
    """True when a space is really drawn between two letters, and not hidden under one of them."""
    gap = before.left - after.right
    if gap > 2.5:
        return True
    return gap > 1 and any(s.left < before.left and s.right > after.right for s in spaces)
