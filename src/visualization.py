from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import ConfusionMatrixDisplay

from .config import OUTPUT_DIR


def ensure_output_dir(output_dir: Path = OUTPUT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_cluster_plot(x_matrix: Any, labels: list[str], title: str, filename: str, output_dir: Path = OUTPUT_DIR) -> str:
    output_dir = ensure_output_dir(output_dir)
    if x_matrix.shape[1] > 2:
        reducer = TruncatedSVD(n_components=2, random_state=21)
        coords = reducer.fit_transform(x_matrix)
    else:
        coords = x_matrix.toarray() if hasattr(x_matrix, "toarray") else np.asarray(x_matrix)
    plt.figure(figsize=(8, 6))
    for label in sorted(set(labels)):
        mask = np.array(labels) == label
        plt.scatter(coords[mask, 0], coords[mask, 1], label=label, alpha=0.75)
    plt.title(title)
    plt.xlabel("component 1")
    plt.ylabel("component 2")
    plt.legend(fontsize=8, loc="best")
    plt.tight_layout()
    path = output_dir / filename
    plt.savefig(path, dpi=160)
    plt.close()
    return str(path)


def save_confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str], title: str, filename: str, output_dir: Path = OUTPUT_DIR) -> str:
    output_dir = ensure_output_dir(output_dir)
    plt.figure(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, xticks_rotation=45)
    plt.title(title)
    plt.tight_layout()
    path = output_dir / filename
    plt.savefig(path, dpi=160)
    plt.close()
    return str(path)


def save_metrics_comparison(before: dict[str, float], after: dict[str, float], filename: str = "metrics_comparison.png", output_dir: Path = OUTPUT_DIR) -> str:
    output_dir = ensure_output_dir(output_dir)
    metric_names = ["precision_macro", "recall_macro", "f1_macro", "accuracy"]
    x = np.arange(len(metric_names))
    width = 0.35
    before_values = [before.get(metric, 0.0) for metric in metric_names]
    after_values = [after.get(metric, 0.0) for metric in metric_names]
    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, before_values, width, label="before optimization")
    plt.bar(x + width / 2, after_values, width, label="after optimization")
    plt.xticks(x, metric_names, rotation=20)
    plt.ylim(0, 1.05)
    plt.ylabel("score")
    plt.title("Classification metrics before and after optimization")
    plt.legend()
    plt.tight_layout()
    path = output_dir / filename
    plt.savefig(path, dpi=160)
    plt.close()
    return str(path)
