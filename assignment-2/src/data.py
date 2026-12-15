"""Loading the Scania APS data.

The UCI files contain a licence preamble before the actual CSV header, so the
header is located first and only the table is read. Missing values are marked
as ``na`` in the source and are kept as missing here. Filling them belongs to
the model pipelines.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "aps_failure_training_set.csv"
TEST_PATH = DATA_DIR / "aps_failure_test_set.csv"

TARGET = "class"
POSITIVE_LABEL = "pos"


def _header_row(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle):
            if line.strip().lower().startswith("class,"):
                return number
    raise ValueError(f"CSV header not found in {path}")


def read_split(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read one UCI split and return features and the binary target."""
    frame = pd.read_csv(path, skiprows=_header_row(path), na_values=["na", "NA", ""])
    frame.columns = [str(column).strip() for column in frame.columns]
    target = (
        frame[TARGET]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq(POSITIVE_LABEL)
        .astype(int)
        .rename("aps_failure")
    )
    features = frame.drop(columns=[TARGET]).astype(float)
    return features, target


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return the original 60 000 / 16 000 training and test splits."""
    x_train, y_train = read_split(TRAIN_PATH)
    x_test, y_test = read_split(TEST_PATH)
    if len(x_train) != 60_000 or len(x_test) != 16_000:
        raise ValueError("Unexpected number of rows in the UCI files")
    if list(x_train.columns) != list(x_test.columns):
        raise ValueError("Training and test feature columns differ")
    if int(y_train.sum()) != 1_000 or int(y_test.sum()) != 375:
        raise ValueError("Unexpected number of positive cases")
    return x_train, x_test, y_train, y_test


def split_summary(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    rows = []
    for name, x, y in [("train", x_train, y_train), ("test", x_test, y_test)]:
        rows.append(
            {
                "split": name,
                "rows": len(y),
                "positive": int(y.sum()),
                "negative": int((1 - y).sum()),
                "positive_share": float(y.mean()),
                "features": x.shape[1],
                "missing_cells": int(x.isna().sum().sum()),
                "missing_features": int(x.isna().any().sum()),
            }
        )
    return pd.DataFrame(rows)
