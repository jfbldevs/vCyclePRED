#!/usr/bin/env python3
"""Evaluate vCyclePRED classifiers on precomputed ESM2 embeddings.

The analysis follows the manuscript design:

1. Fixed stratified 80/20 train/test split.
2. CV-10 and/or LOOCV are performed only on the 80% training split.
3. The independent 20% test set is evaluated after fitting each algorithm on
   the full training split.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


METRICS = ("accuracy", "recall", "precision", "f1", "mcc", "roc_auc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--cv-folds", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--validation", choices=("cv10", "loocv", "both"), default="both")
    parser.add_argument("--algorithm", action="append", help="Optional subset; may be repeated.")
    parser.add_argument("--n-jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--hgb-iterations", type=int, default=200)
    parser.add_argument("--mlp-max-iter", type=int, default=800)
    return parser.parse_args()


def load_labels(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_dataset(embedding_dir: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]], dict[str, Any]]:
    X = np.load(embedding_dir / "binary_X.npy").astype(np.float32, copy=False)
    y = np.load(embedding_dir / "binary_y.npy").astype(np.int64, copy=False)
    labels = load_labels(embedding_dir / "binary_labels.csv")
    metadata_path = embedding_dir / "binary_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(f"Invalid X/y shapes: X={X.shape}, y={y.shape}")
    if len(labels) != len(y):
        raise ValueError(f"Label rows ({len(labels)}) do not match y length ({len(y)}).")
    if not np.isfinite(X).all():
        raise ValueError("Embedding matrix contains non-finite values.")
    return X, y, labels, metadata


def build_algorithms(args: argparse.Namespace) -> OrderedDict[str, Any]:
    algorithms: OrderedDict[str, Any] = OrderedDict(
        [
            (
                "logistic_regression",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        (
                            "model",
                            LogisticRegression(
                                solver="lbfgs",
                                class_weight="balanced",
                                max_iter=5000,
                                random_state=args.random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "linear_svm",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        (
                            "model",
                            LinearSVC(
                                C=1.0,
                                class_weight="balanced",
                                dual="auto",
                                max_iter=20000,
                                random_state=args.random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "rbf_svm",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        (
                            "model",
                            SVC(
                                C=1.0,
                                kernel="rbf",
                                gamma="scale",
                                class_weight="balanced",
                                probability=True,
                                cache_size=1000,
                                random_state=args.random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "random_forest",
                RandomForestClassifier(
                    n_estimators=args.n_estimators,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                ),
            ),
            (
                "extra_trees",
                ExtraTreesClassifier(
                    n_estimators=args.n_estimators,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                ),
            ),
            (
                "gradient_boosting",
                HistGradientBoostingClassifier(
                    max_iter=args.hgb_iterations,
                    learning_rate=0.05,
                    early_stopping=True,
                    random_state=args.random_state,
                ),
            ),
            (
                "knn",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("model", KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=args.n_jobs)),
                    ]
                ),
            ),
            (
                "mlp",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        (
                            "model",
                            MLPClassifier(
                                hidden_layer_sizes=(256, 64),
                                activation="relu",
                                solver="adam",
                                alpha=1e-4,
                                batch_size=64,
                                learning_rate_init=1e-3,
                                max_iter=args.mlp_max_iter,
                                early_stopping=True,
                                validation_fraction=0.1,
                                random_state=args.random_state,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )

    if args.algorithm:
        missing = sorted(set(args.algorithm) - set(algorithms))
        if missing:
            raise ValueError(f"Unknown algorithms: {missing}")
        algorithms = OrderedDict((name, algorithms[name]) for name in args.algorithm)
    return algorithms


def positive_scores(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return scores if scores.ndim == 1 else scores[:, 1]
    return model.predict(X).astype(float)


def metric_values(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def out_of_fold_predictions(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    splitter: Any,
) -> tuple[np.ndarray, np.ndarray]:
    y_pred = np.zeros_like(y_train)
    y_score = np.zeros(len(y_train), dtype=float)

    for fold_train, fold_valid in splitter.split(X_train, y_train):
        model = clone(estimator)
        model.fit(X_train[fold_train], y_train[fold_train])
        y_pred[fold_valid] = model.predict(X_train[fold_valid])
        y_score[fold_valid] = positive_scores(model, X_train[fold_valid])
    return y_pred, y_score


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def evaluate(
    *,
    validation_name: str,
    splitter: Any,
    algorithm_name: str,
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    labels: list[dict[str, str]],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    started = time.time()
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    valid_pred, valid_score = out_of_fold_predictions(estimator, X_train, y_train, splitter)
    valid_metrics = metric_values(y_train, valid_pred, valid_score)

    final_model = clone(estimator)
    final_model.fit(X_train, y_train)
    test_pred = final_model.predict(X_test)
    test_score = positive_scores(final_model, X_test)
    test_metrics = metric_values(y_test, test_pred, test_score)

    summary = {
        "validation": validation_name,
        "algorithm": algorithm_name,
        "train_n": len(train_idx),
        "test_n": len(test_idx),
        "n_folds": int(splitter.get_n_splits(X_train, y_train)),
        "train_positive": int(np.sum(y_train == 1)),
        "train_negative": int(np.sum(y_train == 0)),
        "test_positive": int(np.sum(y_test == 1)),
        "test_negative": int(np.sum(y_test == 0)),
        "elapsed_seconds": round(time.time() - started, 3),
        **{f"train_validation_{metric}": round(value, 6) for metric, value in valid_metrics.items()},
        **{f"test_{metric}": round(value, 6) for metric, value in test_metrics.items()},
    }

    prediction_rows: list[dict[str, Any]] = []
    for local_i, global_i in enumerate(train_idx):
        prediction_rows.append(
            {
                "validation": validation_name,
                "algorithm": algorithm_name,
                "split": "training_out_of_fold",
                "embedding_row_index": int(global_i),
                "sequence_id": labels[int(global_i)]["sequence_id"],
                "true_label": int(y[global_i]),
                "pred_label": int(valid_pred[local_i]),
                "positive_score": float(valid_score[local_i]),
            }
        )
    for local_i, global_i in enumerate(test_idx):
        prediction_rows.append(
            {
                "validation": validation_name,
                "algorithm": algorithm_name,
                "split": "independent_test",
                "embedding_row_index": int(global_i),
                "sequence_id": labels[int(global_i)]["sequence_id"],
                "true_label": int(y[global_i]),
                "pred_label": int(test_pred[local_i]),
                "positive_score": float(test_score[local_i]),
            }
        )
    return summary, prediction_rows


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    X, y, labels, metadata = load_dataset(args.embedding_dir)
    algorithms = build_algorithms(args)

    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    validations: list[tuple[str, Any]] = []
    if args.validation in {"cv10", "both"}:
        validations.append(
            (
                "cv10",
                StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state),
            )
        )
    if args.validation in {"loocv", "both"}:
        validations.append(("loocv", LeaveOneOut()))

    summary_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for validation_name, splitter in validations:
        for algorithm_name, estimator in algorithms.items():
            print(json.dumps({"event": "evaluate", "validation": validation_name, "algorithm": algorithm_name}), flush=True)
            summary, predictions = evaluate(
                validation_name=validation_name,
                splitter=splitter,
                algorithm_name=algorithm_name,
                estimator=estimator,
                X=X,
                y=y,
                labels=labels,
                train_idx=train_idx,
                test_idx=test_idx,
            )
            summary_rows.append(summary)
            prediction_rows.extend(predictions)

    summary_fields = [
        "validation",
        "algorithm",
        "train_n",
        "test_n",
        "n_folds",
        "train_positive",
        "train_negative",
        "test_positive",
        "test_negative",
        "elapsed_seconds",
        *[f"train_validation_{metric}" for metric in METRICS],
        *[f"test_{metric}" for metric in METRICS],
    ]
    prediction_fields = [
        "validation",
        "algorithm",
        "split",
        "embedding_row_index",
        "sequence_id",
        "true_label",
        "pred_label",
        "positive_score",
    ]

    write_csv(args.output_dir / "summary.csv", summary_rows, summary_fields)
    write_csv(args.output_dir / "predictions.csv", prediction_rows, prediction_fields)
    run_config = {
        "embedding_dir": str(args.embedding_dir),
        "output_dir": str(args.output_dir),
        "test_size": args.test_size,
        "random_state": args.random_state,
        "validation": args.validation,
        "algorithms": list(algorithms),
        "train_n": int(len(train_idx)),
        "test_n": int(len(test_idx)),
        "metadata": metadata,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", "output_dir": str(args.output_dir)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
