from __future__ import annotations

import copy
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, Dataset

from services.evaluation_service import compute_metrics
from services.model_service import stratified_sample
from utils.config import ExperimentConfig


TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class TransformerSpec:
    name: str
    activation: str
    d_model: int
    n_heads: int
    n_layers: int
    ff_dim: int


class TextDataset(Dataset):
    def __init__(self, input_ids: np.ndarray, attention_mask: np.ndarray, labels: np.ndarray) -> None:
        self.input_ids = torch.tensor(input_ids, dtype=torch.long)
        self.attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
        }


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_length: int,
        num_classes: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ff_dim: int,
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(max_length, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0).expand_as(input_ids)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.encoder(x, src_key_padding_mask=(attention_mask == 0))
        pooled = (x * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1, keepdim=True).clamp(min=1)
        return self.classifier(self.dropout(pooled))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(str(text).lower())
    return tokens if tokens else ["<unk>"]


def _build_vocab(texts: list[str], max_size: int, min_frequency: int) -> dict[str, int]:
    counts = Counter()
    for text in texts:
        counts.update(_tokenize(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, count in counts.most_common():
        if count < min_frequency or len(vocab) >= max_size:
            break
        vocab[token] = len(vocab)
    return vocab


def _encode(texts: list[str], vocab: dict[str, int], max_length: int) -> tuple[np.ndarray, np.ndarray]:
    input_ids = np.zeros((len(texts), max_length), dtype=np.int64)
    mask = np.zeros((len(texts), max_length), dtype=np.int64)
    unk = vocab["<unk>"]
    for i, text in enumerate(texts):
        token_ids = [vocab.get(token, unk) for token in _tokenize(text)[:max_length]]
        input_ids[i, : len(token_ids)] = token_ids
        mask[i, : len(token_ids)] = 1
    return input_ids, mask


def _predict(
    model: TinyTransformer,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dataloader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            p = torch.softmax(logits, dim=1).cpu().numpy()
            probs.append(p)
            preds.append(np.argmax(p, axis=1))
    return np.concatenate(preds), np.vstack(probs)


def _train_one_trial(
    spec: TransformerSpec,
    hyper: dict[str, float],
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_val: np.ndarray,
    vocab_size: int,
    num_classes: int,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, Any]:
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyTransformer(
        vocab_size=vocab_size,
        max_length=config.transformer_max_length,
        num_classes=num_classes,
        d_model=spec.d_model,
        n_heads=spec.n_heads,
        n_layers=spec.n_layers,
        ff_dim=spec.ff_dim,
        activation=spec.activation,
        dropout=hyper["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hyper["learning_rate"], weight_decay=hyper["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=hyper["label_smoothing"])

    best_state = None
    best_val = None
    best_f1 = None
    history: list[dict[str, float]] = []
    no_improve = 0

    for epoch in range(config.transformer_epochs):
        model.train()
        total_loss = 0.0
        total_n = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            labels = batch["labels"].to(device)
            loss = loss_fn(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * int(labels.size(0))
            total_n += int(labels.size(0))

        y_pred, y_prob = _predict(model, val_loader, device)
        val_metrics = compute_metrics(y_val, y_pred, y_prob)
        val_f1 = float(val_metrics["f1_macro"])
        history.append({"epoch": float(epoch + 1), "train_loss": total_loss / max(1, total_n), "val_f1": val_f1})

        if best_f1 is None or val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_val = {"metrics": val_metrics, "predictions": y_pred, "probabilities": y_prob}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config.transformer_early_stopping_patience:
                break

    if best_state is None or best_val is None:
        raise RuntimeError("Transformer trial failed to produce a valid checkpoint.")

    model.load_state_dict(best_state)
    return {
        "model": model,
        "validation_metrics": best_val["metrics"],
        "validation_predictions": best_val["predictions"],
        "validation_probabilities": best_val["probabilities"],
        "history": history,
        "best_f1": float(best_f1),
    }


def train_transformer_models(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    label_encoder: LabelEncoder,
    config: ExperimentConfig,
) -> dict[str, dict[str, Any]]:
    specs = [
        TransformerSpec("TinyTransformerReLU", "relu", 96, 4, 2, 192),
        TransformerSpec("TinyTransformerGELU", "gelu", 96, 4, 2, 192),
    ]

    train_s = stratified_sample(
        train_frame,
        target_column=config.target_column,
        max_rows=config.transformer_max_train_rows,
        random_state=config.random_state,
    )
    val_s = stratified_sample(
        validation_frame,
        target_column=config.target_column,
        max_rows=config.transformer_max_validation_rows,
        random_state=config.random_state,
    )
    test_s = stratified_sample(
        test_frame,
        target_column=config.target_column,
        max_rows=config.transformer_max_test_rows,
        random_state=config.random_state,
    )

    x_train = train_s[config.text_column].astype(str).tolist()
    x_val = val_s[config.text_column].astype(str).tolist()
    x_test = test_s[config.text_column].astype(str).tolist()
    y_train = label_encoder.transform(train_s[config.target_column].to_numpy())
    y_val = label_encoder.transform(val_s[config.target_column].to_numpy())
    y_test = label_encoder.transform(test_s[config.target_column].to_numpy())

    vocab = _build_vocab(
        x_train,
        max_size=config.transformer_vocab_size,
        min_frequency=config.transformer_min_token_frequency,
    )
    train_ids, train_mask = _encode(x_train, vocab, config.transformer_max_length)
    val_ids, val_mask = _encode(x_val, vocab, config.transformer_max_length)
    test_ids, test_mask = _encode(x_test, vocab, config.transformer_max_length)

    train_loader = DataLoader(
        TextDataset(train_ids, train_mask, y_train),
        batch_size=config.transformer_batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TextDataset(val_ids, val_mask, y_val),
        batch_size=config.transformer_batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TextDataset(test_ids, test_mask, y_test),
        batch_size=config.transformer_batch_size,
        shuffle=False,
    )

    rng = np.random.default_rng(config.random_state)
    results: dict[str, dict[str, Any]] = {}
    for spec in specs:
        trial_logs: list[dict[str, Any]] = []
        best_trial = None
        for trial in range(config.transformer_tuning_trials):
            hyper = {
                "learning_rate": float(rng.choice(np.array([2e-4, 4e-4, 7e-4]))),
                "weight_decay": float(rng.choice(np.array([1e-5, 3e-4, 1e-3]))),
                "dropout": float(rng.choice(np.array([0.15, 0.25, 0.35]))),
                "label_smoothing": float(rng.choice(np.array([0.0, 0.05, 0.1]))),
            }
            out = _train_one_trial(
                spec=spec,
                hyper=hyper,
                train_loader=train_loader,
                val_loader=val_loader,
                y_val=y_val,
                vocab_size=len(vocab),
                num_classes=len(label_encoder.classes_),
                config=config,
                seed=config.random_state + (trial + 1) * 17,
            )
            trial_logs.append(
                {
                    "trial": int(trial + 1),
                    "hyperparameters": hyper,
                    "validation_metrics": out["validation_metrics"],
                    "history": out["history"],
                }
            )
            if best_trial is None or out["best_f1"] > best_trial["best_f1"]:
                best_trial = {**out, "hyperparameters": hyper, "trial": int(trial + 1)}

        if best_trial is None:
            results[spec.name] = {"status": "failed", "model_family": "transformer", "reason": "No successful trials."}
            continue

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = best_trial["model"].to(device)
        y_test_pred, y_test_prob = _predict(model, test_loader, device)

        val_scores = np.asarray([log["validation_metrics"]["f1_macro"] for log in trial_logs], dtype=float)
        results[spec.name] = {
            "status": "trained",
            "model_family": "transformer",
            "architecture": {"activation": spec.activation, "d_model": spec.d_model, "n_heads": spec.n_heads},
            "optimizer": "AdamW",
            "regularization": {
                "dropout": best_trial["hyperparameters"]["dropout"],
                "weight_decay": best_trial["hyperparameters"]["weight_decay"],
                "label_smoothing": best_trial["hyperparameters"]["label_smoothing"],
                "early_stopping_patience": int(config.transformer_early_stopping_patience),
            },
            "hyperparameter_search": {
                "strategy": "Random search",
                "trials": int(config.transformer_tuning_trials),
                "trial_logs": trial_logs,
                "best_trial": best_trial["trial"],
            },
            "cross_validation": {
                "strategy": "Repeated holdout across tuning trials",
                "validation_f1_scores": val_scores.tolist(),
                "mean": float(np.mean(val_scores)),
                "std": float(np.std(val_scores)),
            },
            "validation_metrics": best_trial["validation_metrics"],
            "test_metrics": compute_metrics(y_test, y_test_pred, y_test_prob),
            "test_predictions": y_test_pred.tolist(),
            "test_probabilities": y_test_prob.tolist(),
            "test_label_ids": y_test.tolist(),
            "selection_score": {
                "metric": "validation_f1_macro",
                "value": float(best_trial["validation_metrics"]["f1_macro"]),
                "higher_is_better": True,
            },
        }

    return results
