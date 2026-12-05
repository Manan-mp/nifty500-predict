"""Strict time-based train / val / test splits across all tickers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config


@dataclass
class SplitInfo:
    train_end: pd.Timestamp     # last timestamp in train
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def as_dict(self) -> dict:
        return {k: str(v) for k, v in self.__dict__.items()}


def compute_splits(datetimes: pd.Series, gap: int = config.SPLIT_GAP) -> SplitInfo:
    """70/15/15 by unique timestamp across ALL tickers, with `gap` empty candles between.

    Never shuffled: every train timestamp is earlier than every val timestamp, which is
    earlier than every test timestamp.
    """
    ts = np.sort(pd.unique(datetimes))
    n = len(ts)
    usable = n - 2 * gap
    n_tr = int(usable * config.TRAIN_FRAC)
    n_va = int(usable * config.VAL_FRAC)
    val_i = n_tr + gap
    test_i = val_i + n_va + gap
    return SplitInfo(
        train_end=pd.Timestamp(ts[n_tr - 1]),
        val_start=pd.Timestamp(ts[val_i]),
        val_end=pd.Timestamp(ts[val_i + n_va - 1]),
        test_start=pd.Timestamp(ts[test_i]),
        test_end=pd.Timestamp(ts[-1]),
    )


def assign_split(df: pd.DataFrame, s: SplitInfo) -> np.ndarray:
    """'train' / 'val' / 'test' / 'gap' per row."""
    dt = df["datetime"]
    split = np.full(len(df), "gap", dtype=object)
    split[(dt <= s.train_end).to_numpy()] = "train"
    split[((dt >= s.val_start) & (dt <= s.val_end)).to_numpy()] = "val"
    split[(dt >= s.test_start).to_numpy()] = "test"
    return split
