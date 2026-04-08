import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def ensure_directories(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_json(payload: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def save_dataframe_csv(dataframe: pd.DataFrame, path: Path) -> None:
    dataframe.to_csv(path, index=False)

