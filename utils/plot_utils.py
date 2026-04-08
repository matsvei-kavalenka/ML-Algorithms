import os
from pathlib import Path
from typing import Iterable, Sequence

_MPL_CONFIG_DIR = Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    output_path: Path,
    title: str,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels))
    plt.figure(figsize=(9, 7))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_tsne(
    features: sparse.spmatrix | np.ndarray,
    labels: Iterable[str],
    output_path: Path,
    random_state: int,
    max_points: int = 2000,
) -> None:
    labels_array = np.asarray(list(labels))
    feature_count = features.shape[0]
    if feature_count == 0:
        return

    if feature_count > max_points:
        rng = np.random.default_rng(seed=random_state)
        selected_indices = rng.choice(feature_count, size=max_points, replace=False)
        labels_array = labels_array[selected_indices]
        features = features[selected_indices]

    if sparse.issparse(features):
        n_components = min(50, max(2, features.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        reduced = svd.fit_transform(features)
    else:
        reduced = np.asarray(features)

    perplexity = max(5, min(30, (reduced.shape[0] - 1) // 3))
    tsne = TSNE(
        n_components=2,
        random_state=random_state,
        learning_rate="auto",
        init="pca",
        perplexity=perplexity,
    )
    points = tsne.fit_transform(reduced)

    plt.figure(figsize=(9, 7))
    sns.scatterplot(x=points[:, 0], y=points[:, 1], hue=labels_array, palette="tab10", s=30, linewidth=0)
    plt.title("t-SNE Projection of Test Set Text Features")
    plt.xlabel("t-SNE component 1")
    plt.ylabel("t-SNE component 2")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
