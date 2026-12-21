from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FEATURES_PATH = DATA_DIR / "secom.data"
LABELS_PATH = DATA_DIR / "secom_labels.data"

RANDOM_STATE = 42


def load_raw() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    x = pd.read_csv(FEATURES_PATH, sep=r"\s+", header=None, engine="python")
    x.columns = [f"f{i:03d}" for i in range(x.shape[1])]
    labels = pd.read_csv(LABELS_PATH, sep=r"\s+", header=None, engine="python")
    # File format: label  "DD/MM/YYYY HH:MM:SS" (timestamp may be split by whitespace)
    if labels.shape[1] == 2:
        labels.columns = ["label", "timestamp"]
        ts_raw = labels["timestamp"].astype(str).str.strip().str.strip('"')
    else:
        labels.columns = ["label", "date", "time"]
        ts_raw = (labels["date"].astype(str).str.strip() + " " + labels["time"].astype(str).str.strip()).str.strip('"')
    y = (labels["label"].astype(int) == 1).astype(int).rename("fail")
    ts = pd.to_datetime(ts_raw, format="%d/%m/%Y %H:%M:%S", errors="coerce").rename("timestamp")
    return x, y, ts


def make_splits(x: pd.DataFrame, y: pd.Series, ts: pd.Series):
    idx = np.arange(len(y))
    x_train, x_test, y_train, y_test, idx_train, idx_test = train_test_split(
        x, y, idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    # Хронологическое разбиение. Наблюдения с одинаковой меткой времени
    # относятся к одной партии и не разделяются между обучением и тестом.
    order = np.argsort(ts.values.astype("datetime64[ns]"), kind="stable")
    times = ts.values[order]
    cut = int(len(order) * 0.8)
    boundary = times[cut]
    time_train_idx = pd.Index(order[times < boundary])
    time_test_idx = pd.Index(order[times >= boundary])
    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "idx_train": pd.Index(idx_train),
        "idx_test": pd.Index(idx_test),
        "x_time_train": x.loc[time_train_idx].reset_index(drop=True),
        "x_time_test": x.loc[time_test_idx].reset_index(drop=True),
        "y_time_train": y.loc[time_train_idx].reset_index(drop=True),
        "y_time_test": y.loc[time_test_idx].reset_index(drop=True),
        "ts_time_train": ts.loc[time_train_idx].reset_index(drop=True),
        "ts_time_test": ts.loc[time_test_idx].reset_index(drop=True),
    }


def split_summary(y_train: pd.Series, y_test: pd.Series, name: str) -> dict:
    def part(label, y):
        n = len(y)
        pos = int(y.sum())
        return {
            "split": name,
            "part": label,
            "rows": n,
            "fail": pos,
            "pass": n - pos,
            "fail_share": pos / n,
        }
    return [part("train", y_train), part("test", y_test)]
