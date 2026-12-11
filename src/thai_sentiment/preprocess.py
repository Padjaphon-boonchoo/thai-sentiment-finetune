"""Text cleaning shared by training and serving, so both see the same input.

WangchanBERTa was pre-trained on lower-cased text where spaces are written as the
special token ``<_>``; feeding raw spaces silently hurts accuracy.
"""

import html
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_REPEAT = re.compile(r"(.)\1{3,}")  # 4+ copies of a character, e.g. "555555" or "มากกกกก"
_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    text = html.unescape(text).lower()
    text = _URL.sub(" ", text)
    text = _REPEAT.sub(r"\1\1\1", text)
    return _SPACES.sub(" ", text).strip()


def for_wangchanberta(text: str) -> str:
    return clean(text).replace(" ", "<_>")
