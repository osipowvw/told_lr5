from __future__ import annotations

import re
import html
from typing import Iterable

# compact stop-word list to avoid heavyweight external language packages
ENGLISH_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "has", "have", "he", "her", "his", "i", "in", "is", "it", "its", "of", "on", "or",
    "our", "she", "that", "the", "their", "them", "there", "these", "they", "this",
    "to", "was", "we", "were", "with", "you", "your", "about", "into", "over", "after",
    "before", "between", "than", "then", "also", "can", "could", "would", "should", "will",
    "not", "no", "so", "if", "because", "while", "during", "when", "where", "who", "what"
}

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z]{2,}")


def clean_text(text: str) -> str:
    """Normalize text: unescape HTML, lowercase, remove punctuation/digits, remove stop words."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text).lower()
    tokens = TOKEN_RE.findall(text)
    tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def normalize_label(tags: Iterable[str] | None) -> str:
    """Use the first API tag as a target class for classification."""
    if not tags:
        return "unknown"
    for tag in tags:
        normalized = clean_text(str(tag)).replace(" ", "_")
        if normalized:
            return normalized
    return "unknown"


def join_document_text(title: str | None, body: str | None) -> str:
    return f"{title or ''}. {body or ''}".strip()
