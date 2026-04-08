from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> dict[str, float | None]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "roc_auc": None,
    }
    if y_prob is not None:
        try:
            if y_prob.shape[1] == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            metrics["roc_auc"] = None
    return metrics


def summarize_cv(scores: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for name, values in scores.items():
        arr = np.asarray(values, dtype=float)
        summary[name] = {
            "fold_scores": arr.tolist(),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
        }
    return summary


def pick_best_model(results: dict[str, dict[str, Any]]) -> str | None:
    best_name = None
    best_f1 = None
    for name, payload in results.items():
        if payload.get("status") != "trained":
            continue
        f1 = payload.get("validation_metrics", {}).get("f1_macro")
        if f1 is None:
            continue
        if best_f1 is None or float(f1) > best_f1:
            best_f1 = float(f1)
            best_name = name
    return best_name


def recall_false_positive_tradeoff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    negative_class: str = "not_cyberbullying",
) -> dict[str, Any]:
    if negative_class not in class_names:
        raise ValueError(f"Negative class '{negative_class}' not found.")

    negative_idx = class_names.index(negative_class)
    threat_score = 1.0 - y_prob[:, negative_idx]
    y_true_threat = (y_true != negative_idx).astype(int)

    rows: list[dict[str, float | int]] = []
    for threshold in np.round(np.linspace(0.1, 0.9, 9), 2):
        y_pred_threat = (threat_score >= threshold).astype(int)
        tp = int(np.sum((y_pred_threat == 1) & (y_true_threat == 1)))
        fp = int(np.sum((y_pred_threat == 1) & (y_true_threat == 0)))
        tn = int(np.sum((y_pred_threat == 0) & (y_true_threat == 0)))
        fn = int(np.sum((y_pred_threat == 0) & (y_true_threat == 1)))

        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        rows.append(
            {
                "threshold": float(threshold),
                "recall": recall,
                "false_positive_rate": fpr,
                "false_positives": fp,
            }
        )

    best = max(rows, key=lambda row: row["recall"] - row["false_positive_rate"])
    return {
        "negative_class": negative_class,
        "binary_roc_auc": float(roc_auc_score(y_true_threat, threat_score)),
        "threshold_analysis": rows,
        "recommended_operating_point": best,
    }
