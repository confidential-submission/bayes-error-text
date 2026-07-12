from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = config["dataset"]
    source = dataset.get("source", "local")
    if source == "local":
        frame = _read_local(Path(dataset["path"]))
        text_col = dataset["text_column"]
        label_col = dataset["label_column"]
        frame = frame[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
        split = config.get("split", {})
        train, test = train_test_split(
            frame,
            test_size=split.get("test_size", 0.2),
            random_state=split.get("seed", 7),
            stratify=frame["label"] if frame["label"].nunique() > 1 else None,
        )
        return train.reset_index(drop=True), test.reset_index(drop=True)
    if source == "hf":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install the Hugging Face extra with pip install -e '.[hf]'") from exc
        loaded = load_dataset(dataset["name"], dataset.get("subset"))
        train_split = dataset.get("train_split", "train")
        test_split = dataset.get("test_split", "test")
        text_col = dataset["text_column"]
        label_col = dataset["label_column"]
        train = loaded[train_split].to_pandas()[[text_col, label_col]]
        test = loaded[test_split].to_pandas()[[text_col, label_col]]
        return (
            train.rename(columns={text_col: "text", label_col: "label"}).reset_index(drop=True),
            test.rename(columns={text_col: "text", label_col: "label"}).reset_index(drop=True),
        )
    raise ValueError(f"Unknown dataset source: {source}")


def _read_local(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported local dataset format: {path}")
