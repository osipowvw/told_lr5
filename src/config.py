from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class Settings:
    journal_number: int = 21
    source_variant: int = (21 % 3) + 1
    classifier_variant: int = (21 % 4) + 1
    mongo_uri: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    mongo_db: str = os.getenv("MONGO_DB", "tobd_km5_variant_21")
    posts_url: str = os.getenv("DUMMYJSON_POSTS_URL", "https://dummyjson.com/posts")
    random_state: int = 21
    test_size: float = 0.25
    min_class_count: int = 6
    max_docs: int = 0  # 0 means all available from API


settings = Settings()
