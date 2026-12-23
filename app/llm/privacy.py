"""Hide what identifies a person before text leaves for another company. Names and addresses are not found."""

import re

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_RULES = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w"), "[بريد إلكتروني]"),
    (re.compile(r"(?<!\d)[23]\d{13}(?!\d)"), "[رقم قومي]"),
    (re.compile(r"(?<!\d)(?:(?:\+|00)?20[ -]?)?0?1[0125](?:[ -]?\d){8}(?!\d)"), "[رقم هاتف]"),
    (re.compile(r"(?<!\d)\d(?:[ -]?\d){8,}(?!\d)"), "[رقم]"),  # bank accounts, cards and the like
]


def hide_personal_data(text: str) -> str:
    text = text.translate(_DIGITS)
    for pattern, label in _RULES:
        text = pattern.sub(label, text)
    return text
