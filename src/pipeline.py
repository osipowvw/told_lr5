from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline

from .config import OUTPUT_DIR, settings
from .data_fetcher import get_posts, normalize_raw_post
from .database import Store, get_store
from .preprocessing import clean_text, join_document_text, normalize_label
from .visualization import save_cluster_plot, save_confusion_matrix, save_metrics_comparison


def build_documents(raw_posts: list[dict[str, Any]], source_name: str, min_class_count: int = settings.min_class_count) -> pd.DataFrame:
    normalized = [normalize_raw_post(post, source_name) for post in raw_posts]
    rows: list[dict[str, Any]] = []
    for post in normalized:
        raw_text = join_document_text(post["title"], post["body"])
        clean = clean_text(raw_text)
        label = normalize_label(post.get("tags"))
        if clean and label != "unknown":
            rows.append({**post, "raw_text": raw_text, "clean_text": clean, "label": label})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No valid documents after preprocessing")

    class_counts = frame["label"].value_counts()
    allowed = class_counts[class_counts >= min_class_count].index.tolist()
    frame = frame[frame["label"].isin(allowed)].copy()
    if frame["label"].nunique() < 2:
        raise ValueError("Need at least two classes with enough samples")
    return frame.reset_index(drop=True)


def split_ab(frame: pd.DataFrame, test_size: float = settings.test_size) -> tuple[pd.DataFrame, pd.DataFrame]:
    stratify = frame["label"] if frame["label"].value_counts().min() >= 2 else None
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=settings.random_state,
        stratify=stratify,
    )
    train = train.copy()
    test = test.copy()
    train["split_flag"] = "A_train_75"
    test["split_flag"] = "B_test_25"
    return train, test


def fit_vectorizer_and_clusters(texts: list[str], max_features: int, ngram_range: tuple[int, int], n_clusters: int) -> tuple[TfidfVectorizer, Any, np.ndarray, KMeans]:
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, min_df=1)
    x_matrix = vectorizer.fit_transform(texts)
    kmeans = KMeans(n_clusters=n_clusters, random_state=settings.random_state, n_init=10)
    cluster_ids = kmeans.fit_predict(x_matrix)
    return vectorizer, x_matrix, cluster_ids, kmeans


def make_top_vector_records(frame: pd.DataFrame, x_matrix: Any, feature_names: np.ndarray, limit: int = 20) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    csr = x_matrix.tocsr()
    for row_idx, (_, row) in enumerate(frame.iterrows()):
        vec = csr.getrow(row_idx)
        pairs = list(zip(vec.indices, vec.data))
        top = sorted(pairs, key=lambda item: item[1], reverse=True)[:limit]
        features = {str(feature_names[index]): round(float(value), 6) for index, value in top}
        records.append({
            "source_id": int(row["source_id"]),
            "label": row["label"],
            "split_flag": row["split_flag"],
            "cluster": int(row["cluster"]),
            "top_tfidf_features": features,
        })
    return records


def train_random_forest(train: pd.DataFrame, variant: str = "baseline") -> SkPipeline:
    if variant == "optimized":
        vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), min_df=1)
        classifier = RandomForestClassifier(
            n_estimators=350,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=settings.random_state,
            n_jobs=-1,
        )
    else:
        vectorizer = TfidfVectorizer(max_features=400, ngram_range=(1, 1), min_df=1)
        classifier = RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            random_state=settings.random_state,
            n_jobs=-1,
        )
    model = SkPipeline([("tfidf", vectorizer), ("rf", classifier)])
    model.fit(train["clean_text"], train["label"])
    return model


def evaluate(model: SkPipeline, test: pd.DataFrame) -> tuple[dict[str, Any], list[str]]:
    y_true = test["label"].tolist()
    y_pred = model.predict(test["clean_text"]).tolist()
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
        "precision_weighted": round(float(weighted_precision), 4),
        "recall_weighted": round(float(weighted_recall), 4),
        "f1_weighted": round(float(weighted_f1), 4),
        "classification_report": report,
    }
    return metrics, y_pred


def run_pipeline(
    source: str = "api",
    storage: str = "mongo",
    output_dir: Path = OUTPUT_DIR,
    allow_fallback: bool = True,
    max_docs: int = settings.max_docs,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_posts, actual_source = get_posts(source=source, limit=max_docs, allow_fallback=allow_fallback)
    normalized_posts = [normalize_raw_post(post, actual_source) for post in raw_posts]

    try:
        frame = build_documents(raw_posts, actual_source, min_class_count=settings.min_class_count)
    except ValueError:
        if actual_source == "fallback" or not allow_fallback:
            raise
        raw_posts, actual_source = get_posts(source="fallback", allow_fallback=True)
        normalized_posts = [normalize_raw_post(post, actual_source) for post in raw_posts]
        frame = build_documents(raw_posts, actual_source, min_class_count=settings.min_class_count)

    train, test = split_ab(frame)
    full = pd.concat([train, test], ignore_index=True)

    n_clusters = min(max(2, full["label"].nunique()), 8)
    baseline_vectorizer, baseline_x, baseline_clusters, _ = fit_vectorizer_and_clusters(
        full["clean_text"].tolist(), max_features=400, ngram_range=(1, 1), n_clusters=n_clusters
    )
    optimized_vectorizer, optimized_x, optimized_clusters, _ = fit_vectorizer_and_clusters(
        full["clean_text"].tolist(), max_features=1200, ngram_range=(1, 2), n_clusters=n_clusters
    )
    full["cluster"] = optimized_clusters

    baseline_model = train_random_forest(train, variant="baseline")
    optimized_model = train_random_forest(train, variant="optimized")
    before_metrics, before_pred = evaluate(baseline_model, test)
    after_metrics, after_pred = evaluate(optimized_model, test)

    class_labels = sorted(full["label"].unique().tolist())
    visualization_paths = {
        "clusters_before": save_cluster_plot(baseline_x, full["label"].tolist(), "Clusters before optimization: unigram TF-IDF", "clusters_before.png", output_dir),
        "clusters_after": save_cluster_plot(optimized_x, full["label"].tolist(), "Clusters after optimization: unigram+bigram TF-IDF", "clusters_after.png", output_dir),
        "confusion_before": save_confusion_matrix(test["label"].tolist(), before_pred, class_labels, "Random Forest before optimization", "confusion_before.png", output_dir),
        "confusion_after": save_confusion_matrix(test["label"].tolist(), after_pred, class_labels, "Random Forest after optimization", "confusion_after.png", output_dir),
        "metrics_comparison": save_metrics_comparison(before_metrics, after_metrics, "metrics_comparison.png", output_dir),
    }

    full_records = full.to_dict(orient="records")
    for record in full_records:
        if isinstance(record.get("source_id"), np.integer):
            record["source_id"] = int(record["source_id"])
        if isinstance(record.get("user_id"), np.integer):
            record["user_id"] = int(record["user_id"])
        if isinstance(record.get("cluster"), np.integer):
            record["cluster"] = int(record["cluster"])

    feature_names = optimized_vectorizer.get_feature_names_out()
    vector_records = make_top_vector_records(full, optimized_x, feature_names)

    store: Store = get_store(storage=storage, allow_json_fallback=True)
    store.reset()
    store.save_raw_posts(normalized_posts)
    store.save_documents(full_records)
    store.save_vectors(vector_records)

    summary = {
        "journal_number": settings.journal_number,
        "source_variant_formula": "(21 % 3) + 1 = 1",
        "source_variant": "open REST API: DummyJSON posts",
        "classifier_variant_formula": "(21 % 4) + 1 = 2",
        "classifier_variant": "Random Forest",
        "actual_source": actual_source,
        "storage": store.name,
        "documents_total": int(len(full)),
        "train_total": int(len(train)),
        "test_total": int(len(test)),
        "class_distribution": dict(Counter(full["label"])),
        "cluster_count": int(n_clusters),
        "metrics_before_optimization": before_metrics,
        "metrics_after_optimization": after_metrics,
        "visualizations": visualization_paths,
        "quality_improvement_proposal": (
            "Increase labeled data volume, merge rare classes, add bigram TF-IDF features, tune Random Forest hyperparameters, "
            "and compare with linear SVM or transformer embeddings for short text."
        ),
    }
    store.save_metrics(summary)
    with (output_dir / "metrics_report.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary
