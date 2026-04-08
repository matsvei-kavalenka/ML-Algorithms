from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from services.evaluation_service import compute_metrics, summarize_cv
from utils.config import ExperimentConfig


def stratified_sample(
    dataframe: pd.DataFrame,
    target_column: str,
    max_rows: int,
    random_state: int,
) -> pd.DataFrame:
    if len(dataframe) <= max_rows:
        return dataframe.copy()

    parts: list[pd.DataFrame] = []
    proportions = dataframe[target_column].value_counts(normalize=True)
    for label, proportion in proportions.items():
        chunk = dataframe[dataframe[target_column] == label]
        n = max(1, int(round(proportion * max_rows)))
        n = min(n, len(chunk))
        parts.append(chunk.sample(n=n, random_state=random_state))

    sampled = pd.concat(parts, ignore_index=False)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=random_state)
    if len(sampled) < max_rows:
        remaining = dataframe.drop(index=sampled.index, errors="ignore")
        if len(remaining) > 0:
            fill = remaining.sample(n=min(max_rows - len(sampled), len(remaining)), random_state=random_state)
            sampled = pd.concat([sampled, fill], ignore_index=False)
    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def _tfidf(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )


def _predict_with_prob(model: Pipeline, texts: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    y_pred = model.predict(texts)
    y_prob = model.predict_proba(texts) if hasattr(model, "predict_proba") else None
    return np.asarray(y_pred), y_prob


def _tune_model(
    estimator: Pipeline,
    param_grid: dict[str, list[Any]],
    train_texts: list[str],
    y_train: np.ndarray,
    config: ExperimentConfig,
) -> RandomizedSearchCV:
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_grid,
        n_iter=config.classical_search_iterations,
        scoring="f1_macro",
        cv=cv,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        refit=True,
        verbose=0,
    )
    search.fit(train_texts, y_train)
    return search


def assess_balancing_impact(
    original_train_texts: list[str],
    original_train_labels: np.ndarray,
    balanced_train_texts: list[str],
    balanced_train_labels: np.ndarray,
    validation_texts: list[str],
    validation_labels: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, Any]:
    base_model = Pipeline(
        [("tfidf", _tfidf(config.tfidf_max_features)), ("clf", LogisticRegression(max_iter=1200, solver="saga"))]
    )
    base_model.fit(original_train_texts, original_train_labels)
    y_base_pred, y_base_prob = _predict_with_prob(base_model, validation_texts)
    without_balancing = compute_metrics(validation_labels, y_base_pred, y_base_prob)

    balanced_model = Pipeline(
        [("tfidf", _tfidf(config.tfidf_max_features)), ("clf", LogisticRegression(max_iter=1200, solver="saga"))]
    )
    balanced_model.fit(balanced_train_texts, balanced_train_labels)
    y_bal_pred, y_bal_prob = _predict_with_prob(balanced_model, validation_texts)
    with_balancing = compute_metrics(validation_labels, y_bal_pred, y_bal_prob)

    return {
        "without_balancing": without_balancing,
        "with_balancing": with_balancing,
        "delta_f1_macro": float(with_balancing["f1_macro"] - without_balancing["f1_macro"]),
        "delta_recall_macro": float(with_balancing["recall_macro"] - without_balancing["recall_macro"]),
    }


def train_classical_models(
    train_texts: list[str],
    y_train: np.ndarray,
    validation_texts: list[str],
    y_validation: np.ndarray,
    test_texts: list[str],
    y_test: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, dict[str, Any]]:
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    results: dict[str, dict[str, Any]] = {}

    model_specs: list[tuple[str, Pipeline, dict[str, list[Any]]]] = [
        (
            "LogisticRegression",
            Pipeline(
                [
                    ("tfidf", _tfidf(config.tfidf_max_features)),
                    (
                        "clf",
                        LogisticRegression(
                            random_state=config.random_state,
                            solver="saga",
                            max_iter=2000,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__max_features": [14000, 22000, config.tfidf_max_features],
                "clf__C": [0.2, 0.5, 1.0, 2.0, 4.0],
                "clf__l1_ratio": [0.0, 1.0],
            },
        ),
        (
            "RandomForest",
            Pipeline(
                [
                    ("tfidf", _tfidf(config.tfidf_max_features)),
                    (
                        "clf",
                        RandomForestClassifier(
                            random_state=config.random_state,
                            n_jobs=config.n_jobs,
                            class_weight="balanced_subsample",
                        ),
                    ),
                ]
            ),
            {
                "tfidf__max_features": [10000, 18000, 26000],
                "clf__n_estimators": [220, 350, 500],
                "clf__max_depth": [None, 24, 40],
                "clf__min_samples_split": [2, 4, 8],
                "clf__min_samples_leaf": [1, 2, 4],
            },
        ),
    ]

    for name, estimator, param_grid in model_specs:
        search = _tune_model(estimator, param_grid, train_texts, y_train, config)
        best = search.best_estimator_

        y_val_pred, y_val_prob = _predict_with_prob(best, validation_texts)
        y_test_pred, y_test_prob = _predict_with_prob(best, test_texts)

        scores = cross_validate(
            best,
            train_texts,
            y_train,
            cv=cv,
            n_jobs=config.n_jobs,
            scoring={
                "accuracy": "accuracy",
                "precision_macro": "precision_macro",
                "recall_macro": "recall_macro",
                "f1_macro": "f1_macro",
                "roc_auc": "roc_auc_ovr",
            },
            return_train_score=False,
        )
        cv_summary = summarize_cv(
            {k.replace("test_", ""): np.asarray(v, dtype=float) for k, v in scores.items() if k.startswith("test_")}
        )

        results[name] = {
            "status": "trained",
            "model_family": "classical",
            "best_params": search.best_params_,
            "hyperparameter_search": {
                "strategy": "RandomizedSearchCV",
                "iterations": int(config.classical_search_iterations),
            },
            "cross_validation": {
                "strategy": "StratifiedKFold",
                "folds": int(config.cv_folds),
                "stability": cv_summary,
            },
            "validation_metrics": compute_metrics(y_validation, y_val_pred, y_val_prob),
            "test_metrics": compute_metrics(y_test, y_test_pred, y_test_prob),
            "test_predictions": y_test_pred.tolist(),
            "test_probabilities": y_test_prob.tolist() if y_test_prob is not None else None,
            "selection_score": {
                "metric": "validation_f1_macro",
                "value": float(compute_metrics(y_validation, y_val_pred, y_val_prob)["f1_macro"]),
                "higher_is_better": True,
            },
        }

    return results
