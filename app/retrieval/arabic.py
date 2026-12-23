"""One way to prepare Arabic for keyword search, used for both the law and the question.

The result is only for matching. What people read is always the text as printed.
"""

import re

_MARKS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
_WORD = re.compile(r"[\u0621-\u064a]+|[a-z]+|\d+")
_SAME_LETTER = str.maketrans("أإآٱىةؤئ٠١٢٣٤٥٦٧٨٩", "اااايهوي0123456789")

_PREFIXES = ("وبال", "وكال", "وال", "بال", "كال", "فال", "ولل", "لل", "ال")
_SUFFIXES = ("هما", "كما", "ها", "هم", "هن", "ان", "ات", "ون", "ين", "يه", "نا", "ه", "ي")

_STOPWORDS = """
في من على الى عن مع او ان ما هل ثم هو هي هم هذا هذه ذلك تلك التي الذي الذين كل اي ايه كان كانت يكون تكون
لا لم لن قد اذا بعد قبل عند بين حتي كما لكن غير الا به بها له لها فيه فيها منه منها عليه عليها انا انت احنا
اللي ده دي دول عشان علشان مش لو ولا بس كده ليا لي ازاي امتي فين ليه بقالي لسه ينفع عايز عايزه كام كم يا
""".split()


def normalize(text: str) -> str:
    """Unify spellings of the same letter, remove marks, and write digits as 0-9."""
    return _MARKS.sub("", text).translate(_SAME_LETTER).lower()


def stem(word: str) -> str:
    """Remove the article, joined particles and common endings, keeping at least three letters."""
    if len(word) > 4 and word[0] == "و" and word[1:3] != "ال":
        word = word[1:]
    for prefix in _PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            word = word[len(prefix) :]
            break
    for _ in range(2):  # إجازاته has two endings: ه then ات
        for suffix in _SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
    return word


_STOPWORDS = {normalize(word) for word in _STOPWORDS}


def tokens(text: str) -> list[str]:
    return [stem(word) for word in _WORD.findall(normalize(text)) if word not in _STOPWORDS]
