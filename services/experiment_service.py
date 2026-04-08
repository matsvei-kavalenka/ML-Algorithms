from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import LabelEncoder

from services.data_service import (
    assess_split_leakage,
    balance_training_set,
    create_stratified_splits,
    load_dataset,
    preprocess_dataset,
)
from services.evaluation_service import pick_best_model, recall_false_positive_tradeoff
from services.model_service import assess_balancing_impact, stratified_sample, train_classical_models
from services.transformer_service import train_transformer_models
from utils.config import ExperimentConfig
from utils.io_utils import ensure_directories, save_json


def _serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [_serializable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _print_model_line(name: str, payload: dict[str, Any]) -> None:
    m = payload["test_metrics"]
    roc_auc = "N/A" if m["roc_auc"] is None else f"{m['roc_auc']:.4f}"
    print(
        f"- {name}: "
        f"acc={m['accuracy']:.4f}, "
        f"prec={m['precision_macro']:.4f}, "
        f"rec={m['recall_macro']:.4f}, "
        f"f1={m['f1_macro']:.4f}, "
        f"roc_auc={roc_auc}"
    )


def run_experiment() -> None:
    config = ExperimentConfig()
    ensure_directories([config.paths.output_dir, config.paths.reports_dir, config.paths.model_artifacts_dir])

    print("1/7 Loading and preprocessing dataset...", flush=True)
    raw = load_dataset(config.paths.data_file)
    clean, preprocessing_info = preprocess_dataset(raw, config.text_column, config.target_column)

    print("2/7 Creating stratified 70/15/15 split and leakage checks...", flush=True)
    split = create_stratified_splits(
        clean,
        target_column=config.target_column,
        train_ratio=config.train_ratio,
        validation_ratio=config.validation_ratio,
        test_ratio=config.test_ratio,
        random_state=config.random_state,
    )
    leakage = assess_split_leakage(split, config.text_column)

    print("3/7 Balancing training data and measuring impact...", flush=True)
    balanced_train, balancing = balance_training_set(
        split.train,
        target_column=config.target_column,
        threshold=config.class_balance_threshold,
        random_state=config.random_state,
    )

    label_encoder = LabelEncoder()
    label_encoder.fit(clean[config.target_column])
    y_val = label_encoder.transform(split.validation[config.target_column].to_numpy())
    y_test = label_encoder.transform(split.test[config.target_column].to_numpy())

    original_train_sample = stratified_sample(
        split.train,
        target_column=config.target_column,
        max_rows=config.classical_max_train_rows,
        random_state=config.random_state,
    )
    balanced_train_sample = stratified_sample(
        balanced_train,
        target_column=config.target_column,
        max_rows=config.classical_max_train_rows,
        random_state=config.random_state,
    )

    balancing_impact = assess_balancing_impact(
        original_train_texts=original_train_sample[config.text_column].tolist(),
        original_train_labels=label_encoder.transform(original_train_sample[config.target_column].to_numpy()),
        balanced_train_texts=balanced_train_sample[config.text_column].tolist(),
        balanced_train_labels=label_encoder.transform(balanced_train_sample[config.target_column].to_numpy()),
        validation_texts=split.validation[config.text_column].tolist(),
        validation_labels=y_val,
        config=config,
    )

    print("4/7 Training + tuning classical models...", flush=True)
    classical = train_classical_models(
        train_texts=balanced_train_sample[config.text_column].tolist(),
        y_train=label_encoder.transform(balanced_train_sample[config.target_column].to_numpy()),
        validation_texts=split.validation[config.text_column].tolist(),
        y_validation=y_val,
        test_texts=split.test[config.text_column].tolist(),
        y_test=y_test,
        config=config,
    )

    print("5/7 Training + tuning transformer models...", flush=True)
    transformers = train_transformer_models(
        train_frame=balanced_train,
        validation_frame=split.validation,
        test_frame=split.test,
        label_encoder=label_encoder,
        config=config,
    )

    print("6/7 Consolidating metrics and operational tradeoffs...", flush=True)
    model_results = {**classical, **transformers}
    best_model = pick_best_model(model_results)
    tradeoff = None
    if best_model is not None:
        p = model_results[best_model]
        probs = p.get("test_probabilities")
        if probs is not None:
            y_true = (
                np.asarray(p["test_label_ids"], dtype=int)
                if p.get("model_family") == "transformer"
                else np.asarray(y_test, dtype=int)
            )
            tradeoff = recall_false_positive_tradeoff(
                y_true=y_true,
                y_prob=np.asarray(probs, dtype=float),
                class_names=list(label_encoder.classes_),
                negative_class="not_cyberbullying",
            )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preprocessing": preprocessing_info,
        "split": {
            "protocol": "stratified_70_15_15",
            "train_rows_pre_balance": int(len(split.train)),
            "train_rows_post_balance": int(len(balanced_train)),
            "validation_rows": int(len(split.validation)),
            "test_rows": int(len(split.test)),
        },
        "leakage_check": leakage,
        "balancing": balancing,
        "balancing_impact": balancing_impact,
        "design_choices": {
            "encoding": {
                "classical": "TF-IDF fitted only on training split",
                "transformer": "Token indices + positional embeddings with vocabulary built from training split only",
            },
            "activation_functions": "ReLU and GELU were tested in two transformer variants.",
            "optimizer": "AdamW for transformers; model-specific solvers for classical baselines.",
            "regularization": "Class balancing, dropout, weight decay, label smoothing, and early stopping.",
        },
        "model_results": model_results,
        "best_model": best_model,
        "operational_tradeoff": tradeoff,
    }

    print("7/7 Saving summary JSON and final console recap...", flush=True)
    save_json(_serializable(summary), config.paths.summary_file)
    print(f"Saved summary: {config.paths.summary_file}", flush=True)
    print("Test metrics:", flush=True)
    for name, payload in sorted(model_results.items()):
        if payload.get("status") == "trained":
            _print_model_line(name, payload)
    if tradeoff is not None:
        rec = tradeoff["recommended_operating_point"]
        print(
            f"Recommended tradeoff threshold={rec['threshold']:.2f} "
            f"(recall={rec['recall']:.4f}, false_positive_rate={rec['false_positive_rate']:.4f})",
            flush=True,
        )
