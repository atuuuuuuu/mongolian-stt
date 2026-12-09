"""Text normalization shared by training and evaluation, so scores are comparable."""
import re

# Latin letters that look like Cyrillic ones and turn up in crowd-sourced transcripts.
_LOOKALIKE = str.maketrans("aceopxyAСEOPXY", "асеорхуАСЕОРХУ")
_PUNCT = re.compile(r"[^\w\s]|_")


def normalize(text: str) -> str:
    text = text.translate(_LOOKALIKE).lower()
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


if __name__ == "__main__":
    assert normalize("Сайн байна уу?  Би—oюутан!") == "сайн байна уу би оюутан"
    assert normalize("Ёс, ЖУРАМ.") == "ёс журам"
    print("ok")
