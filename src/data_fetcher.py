from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from .config import DATA_DIR, settings

FALLBACK_PATH = DATA_DIR / "fallback_posts.json"


def _load_fallback_posts() -> list[dict[str, Any]]:
    with FALLBACK_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def fetch_posts_from_api(limit: int = 0, timeout: int = 20) -> list[dict[str, Any]]:
    """Fetch posts from DummyJSON.

    limit=0 asks the API for all records according to DummyJSON documentation.
    """
    params = {"limit": limit} if limit is not None else None
    response = requests.get(settings.posts_url, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    posts = payload.get("posts") if isinstance(payload, dict) else payload
    if not isinstance(posts, list):
        raise ValueError("API response does not contain a list of posts")
    return posts


def get_posts(source: str = "api", limit: int = 0, allow_fallback: bool = True) -> tuple[list[dict[str, Any]], str]:
    """Return raw posts and the source name actually used."""
    if source == "fallback":
        return _load_fallback_posts(), "fallback"
    try:
        return fetch_posts_from_api(limit=limit), "api"
    except Exception:
        if not allow_fallback:
            raise
        return _load_fallback_posts(), "fallback"


def normalize_raw_post(post: dict[str, Any], source_name: str) -> dict[str, Any]:
    """Map API/fallback records to a stable internal document shape."""
    source_id = int(post.get("id", 0))
    tags = post.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    return {
        "source": source_name,
        "source_id": source_id,
        "source_url": f"https://dummyjson.com/posts/{source_id}" if source_name == "api" else "local:fallback_posts.json",
        "title": str(post.get("title", "")),
        "body": str(post.get("body", "")),
        "tags": list(tags),
        "user_id": post.get("userId"),
        "reactions": post.get("reactions"),
        "views": post.get("views"),
    }
