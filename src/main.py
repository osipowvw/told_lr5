from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import OUTPUT_DIR
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TOBD KM-5 variant 21: clustering and Random Forest classification")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="fetch data, store it, cluster, classify, evaluate and visualize")
    run.add_argument("--source", choices=["api", "fallback"], default="api", help="data source")
    run.add_argument("--storage", choices=["mongo", "json"], default="mongo", help="storage backend")
    run.add_argument("--max-docs", type=int, default=0, help="API limit; 0 means all available posts")
    run.add_argument("--strict-api", action="store_true", help="disable fallback sample when API is unavailable")
    run.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="directory for metrics and visualizations")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        summary = run_pipeline(
            source=args.source,
            storage=args.storage,
            output_dir=args.output_dir,
            allow_fallback=not args.strict_api,
            max_docs=args.max_docs,
        )
        compact = {
            "actual_source": summary["actual_source"],
            "storage": summary["storage"],
            "documents_total": summary["documents_total"],
            "train_total": summary["train_total"],
            "test_total": summary["test_total"],
            "metrics_before_optimization": {
                key: value for key, value in summary["metrics_before_optimization"].items() if key != "classification_report"
            },
            "metrics_after_optimization": {
                key: value for key, value in summary["metrics_after_optimization"].items() if key != "classification_report"
            },
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
