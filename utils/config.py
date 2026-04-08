from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PathConfig:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_file: Path = project_root / "data" / "cyberbullying_tweets.csv"
    output_dir: Path = project_root / "outputs"
    reports_dir: Path = output_dir / "reports"
    model_artifacts_dir: Path = output_dir / "model_artifacts"
    summary_file: Path = reports_dir / "metrics_summary.json"


@dataclass(frozen=True)
class ExperimentConfig:
    random_state: int = 42
    n_jobs: int = 1
    text_column: str = "tweet_text"
    target_column: str = "cyberbullying_type"

    # Required split protocol.
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15

    # Class balancing.
    class_balance_threshold: float = 0.99

    # Classical model setup.
    classical_max_train_rows: int = 8000
    classical_search_iterations: int = 5
    cv_folds: int = 3
    tfidf_max_features: int = 30000

    # Transformer setup (lightweight local transformer encoders).
    transformer_max_train_rows: int = 7000
    transformer_max_validation_rows: int = 2000
    transformer_max_test_rows: int = 3000
    transformer_vocab_size: int = 15000
    transformer_min_token_frequency: int = 2
    transformer_max_length: int = 48
    transformer_batch_size: int = 128
    transformer_epochs: int = 3
    transformer_tuning_trials: int = 3
    transformer_early_stopping_patience: int = 2

    paths: PathConfig = field(default_factory=PathConfig)
