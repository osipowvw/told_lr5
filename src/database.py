from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from pymongo import MongoClient, ASCENDING
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError

from .config import OUTPUT_DIR, settings


class Store(Protocol):
    name: str

    def reset(self) -> None: ...
    def save_raw_posts(self, posts: list[dict[str, Any]]) -> None: ...
    def save_documents(self, documents: list[dict[str, Any]]) -> None: ...
    def save_vectors(self, vectors: list[dict[str, Any]]) -> None: ...
    def save_metrics(self, metrics: dict[str, Any]) -> None: ...


class MongoStore:
    name = "MongoDB"

    def __init__(self, uri: str = settings.mongo_uri, db_name: str = settings.mongo_db):
        self.client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        self.client.admin.command("ping")
        self.db = self.client[db_name]
        self.raw_posts = self.db["raw_posts"]
        self.documents = self.db["documents"]
        self.feature_vectors = self.db["feature_vectors"]
        self.metrics = self.db["metrics"]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self.raw_posts.create_index([("source", ASCENDING), ("source_id", ASCENDING)], unique=True)
        self.documents.create_index([("source_id", ASCENDING)], unique=True)
        self.documents.create_index([("split_flag", ASCENDING), ("label", ASCENDING)])
        self.feature_vectors.create_index([("source_id", ASCENDING)], unique=True)

    def reset(self) -> None:
        self.raw_posts.delete_many({})
        self.documents.delete_many({})
        self.feature_vectors.delete_many({})
        self.metrics.delete_many({})

    def save_raw_posts(self, posts: list[dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        for post in posts:
            doc = {**post, "loaded_at": now}
            self.raw_posts.replace_one(
                {"source": doc["source"], "source_id": doc["source_id"]},
                doc,
                upsert=True,
            )

    def save_documents(self, documents: list[dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        for document in documents:
            doc = {**document, "processed_at": now}
            self.documents.replace_one({"source_id": doc["source_id"]}, doc, upsert=True)

    def save_vectors(self, vectors: list[dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        for vector in vectors:
            doc = {**vector, "created_at": now}
            self.feature_vectors.replace_one({"source_id": doc["source_id"]}, doc, upsert=True)

    def save_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics.insert_one({**metrics, "created_at": datetime.now(timezone.utc).isoformat()})


class JsonStore:
    """Local JSON document store used only when MongoDB is unavailable or for tests."""

    name = "JSON document store"

    def __init__(self, directory: Path = OUTPUT_DIR / "json_store"):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        for file in self.directory.glob("*.json"):
            file.unlink()

    def _write(self, name: str, payload: Any) -> None:
        with (self.directory / name).open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

    def save_raw_posts(self, posts: list[dict[str, Any]]) -> None:
        self._write("raw_posts.json", posts)

    def save_documents(self, documents: list[dict[str, Any]]) -> None:
        self._write("documents.json", documents)

    def save_vectors(self, vectors: list[dict[str, Any]]) -> None:
        self._write("feature_vectors.json", vectors)

    def save_metrics(self, metrics: dict[str, Any]) -> None:
        self._write("metrics.json", metrics)


def get_store(storage: str = "mongo", allow_json_fallback: bool = True) -> Store:
    if storage == "json":
        return JsonStore()
    try:
        return MongoStore()
    except (PyMongoError, ServerSelectionTimeoutError):
        if not allow_json_fallback:
            raise
        return JsonStore()
