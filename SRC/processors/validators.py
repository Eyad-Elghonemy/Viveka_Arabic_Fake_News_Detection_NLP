import re

# Simple constraint used everywhere a user gives us text:
# - on-the-fly training (manual text and uploaded CSV)
# - normal inference (single text and batch)
#
# Rule 1: text must be mostly Arabic.
# Rule 2: text must have a reasonable number of words (not too short, not too long).

ARABIC_RATIO_MIN = 0.6   # at least 60% of the letters must be Arabic letters
MIN_WORDS = 3
MAX_WORDS = 300

_ARABIC_LETTER_RE = re.compile(r'[\u0600-\u06FF]')
_ANY_LETTER_RE = re.compile(r'[^\W\d_]', re.UNICODE)  # any letter, any language


class TextConstraintError(ValueError):
    """Raised when a text fails the Arabic/length constraint."""
    pass


def _arabic_ratio(text: str) -> float:
    letters = _ANY_LETTER_RE.findall(text)
    if not letters:
        return 0.0
    arabic_letters = _ARABIC_LETTER_RE.findall(text)
    return len(arabic_letters) / len(letters)


def validate_news_text(text: str) -> str:
    """
    Check one text against the Arabic + word-count constraint.
    Returns the cleaned (stripped) text if it passes.
    Raises TextConstraintError with an Arabic message if it fails.
    """
    clean = (text or "").strip()

    if not clean:
        raise TextConstraintError("النص فارغ.")

    word_count = len(clean.split())
    if word_count < MIN_WORDS:
        raise TextConstraintError(
            "النص قصير جداً، يجب ألا يقل عن {} كلمات.".format(MIN_WORDS)
        )
    if word_count > MAX_WORDS:
        raise TextConstraintError(
            "النص طويل جداً، يجب ألا يزيد عن {} كلمة.".format(MAX_WORDS)
        )

    if _arabic_ratio(clean) < ARABIC_RATIO_MIN:
        raise TextConstraintError("يجب أن يكون النص باللغة العربية.")

    return clean


def validate_news_texts(texts: list[str]) -> list[str]:
    """
    Check a list of texts. Raises TextConstraintError on the first bad one,
    with the line number included in the message.
    """
    cleaned = []
    for i, t in enumerate(texts, start=1):
        try:
            cleaned.append(validate_news_text(t))
        except TextConstraintError as exc:
            raise TextConstraintError("خبر رقم {}: {}".format(i, exc))
    return cleaned
