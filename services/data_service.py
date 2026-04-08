from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from utils.text_utils import clean_text_series


@dataclass
class SplitDataset:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_dataset(path: str | bytes | PathLike[str]) -> pd.DataFrame:
    return pd.read_csv(path)


def preprocess_dataset(
    dataframe: pd.DataFrame,
    text_column: str,
    target_column: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows_before = len(dataframe)

    frame = dataframe[[text_column, target_column]].copy()
    frame = frame.dropna(subset=[text_column, target_column]).reset_index(drop=True)
    frame[text_column] = clean_text_series(frame[text_column])
    frame = frame[frame[text_column].str.len() > 0].reset_index(drop=True)

    duplicate_pairs = int(frame.duplicated(subset=[text_column, target_column]).sum())
    frame = frame.drop_duplicates(subset=[text_column, target_column]).reset_index(drop=True)

    # If same text appears with multiple labels, keep the most frequent label.
    label_count_per_text = frame.groupby(text_column)[target_column].nunique()
    conflicting_texts = label_count_per_text[label_count_per_text > 1].index
    conflicts = int(len(conflicting_texts))
    if conflicts > 0:
        resolved = (
            frame[frame[text_column].isin(conflicting_texts)]
            .groupby(text_column)[target_column]
            .agg(lambda values: values.mode().iat[0])
            .reset_index()
        )
        frame = pd.concat([frame[~frame[text_column].isin(conflicting_texts)], resolved], ignore_index=True)

    duplicate_texts = int(frame.duplicated(subset=[text_column]).sum())
    frame = frame.drop_duplicates(subset=[text_column]).reset_index(drop=True)

    info = {
        "rows_before": int(rows_before),
        "rows_after": int(len(frame)),
        "rows_removed": int(rows_before - len(frame)),
        "duplicate_text_label_pairs_removed": duplicate_pairs,
        "conflicting_texts_resolved": conflicts,
        "duplicate_texts_removed": duplicate_texts,
    }
    return frame, info


def create_stratified_splits(
    dataframe: pd.DataFrame,
    target_column: str,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    random_state: int,
) -> SplitDataset:
    if abs((train_ratio + validation_ratio + test_ratio) - 1.0) > 1e-9:
        raise ValueError("Train/validation/test ratios must sum to 1.0.")

    train_val, test = train_test_split(
        dataframe,
        test_size=test_ratio,
        stratify=dataframe[target_column],
        random_state=random_state,
    )

    validation_size = validation_ratio / (train_ratio + validation_ratio)
    train, validation = train_test_split(
        train_val,
        test_size=validation_size,
        stratify=train_val[target_column],
        random_state=random_state,
    )

    return SplitDataset(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def assess_split_leakage(split: SplitDataset, text_column: str) -> dict[str, Any]:
    train_texts = set(split.train[text_column].astype(str))
    val_texts = set(split.validation[text_column].astype(str))
    test_texts = set(split.test[text_column].astype(str))

    train_val = len(train_texts & val_texts)
    train_test = len(train_texts & test_texts)
    val_test = len(val_texts & test_texts)
    total = train_val + train_test + val_test

    return {
        "train_validation_overlap": int(train_val),
        "train_test_overlap": int(train_test),
        "validation_test_overlap": int(val_test),
        "total_overlap": int(total),
        "leakage_detected": bool(total > 0),
    }


def class_distribution(target: pd.Series) -> dict[str, Any]:
    counts = target.value_counts().sort_index()
    ratio = float(counts.min() / counts.max())
    return {
        "class_counts": {str(label): int(count) for label, count in counts.items()},
        "imbalance_ratio": ratio,
    }


def balance_training_set(
    train_frame: pd.DataFrame,
    target_column: str,
    threshold: float,
    random_state: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    before = class_distribution(train_frame[target_column])
    if before["imbalance_ratio"] >= threshold:
        return train_frame.copy(), {
            "applied": False,
            "reason": "Class distribution is already close to balanced.",
            "before": before,
            "after": before,
        }

    max_count = max(before["class_counts"].values())
    balanced_parts: list[pd.DataFrame] = []
    for _, subset in train_frame.groupby(target_column):
        if len(subset) < max_count:
            subset = resample(subset, replace=True, n_samples=max_count, random_state=random_state)
        balanced_parts.append(subset)

    balanced = pd.concat(balanced_parts, ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    after = class_distribution(balanced[target_column])

    return balanced, {
        "applied": True,
        "reason": "Random oversampling on the training split only.",
        "before": before,
        "after": after,
    }
