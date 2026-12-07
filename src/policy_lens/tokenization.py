"""Lexical features for insurance vocabulary and policy references."""

import re
import unicodedata


EXCLUSION_CODE = r"\bexcl\s*[-.]?\s*(?P<exclusion>\d{1,3})\b"
_EXCLUSION = re.compile(EXCLUSION_CODE, re.IGNORECASE)
_NUMBER = r"\d+(?:,\d+)*(?:\.\d+)?"
_TOKENS = re.compile(
    rf"₹\s*{_NUMBER}|{_NUMBER}\s*%|\b(?:\d+|[a-z])(?:\.\d+)+\b|{_NUMBER}|[^\W_]+",
)


def tokenize(text: str) -> list[str]:
    """Canonicalize codes and group separators while retaining exact amounts."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _EXCLUSION.sub(lambda match: f"excl{match['exclusion']}", text)
    tokens = []
    for match in _TOKENS.finditer(text):
        token = re.sub(r"[\s,]+", "", match[0])
        tokens.append(token)
        if token.startswith("₹"):
            tokens.append(token[1:])
    return tokens
