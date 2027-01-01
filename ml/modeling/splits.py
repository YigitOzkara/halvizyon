"""Chronological Walk-Forward CV (gap=7 days) and Holdout Test splitters.

Random splitting is strictly forbidden. Every split enforces the hard assertion:
    train_df["target_date"].max() <= eval_df["date"].min()
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ml.config import CV_FOLDS, CV_GAP_DAYS, CV_VAL_DAYS, HOLDOUT_DAYS


@dataclass(frozen=True)
class TimeSplit:
    name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    gap_days: int
    train_idx: pd.Index
    val_idx: pd.Index


def assert_no_temporal_leakage(df: pd.DataFrame, split: TimeSplit) -> None:
    train_max_target = pd.to_datetime(df.loc[split.train_idx, "target_date"]).max()
    val_min_date = pd.to_datetime(df.loc[split.val_idx, "date"]).min()
    if train_max_target > val_min_date:
        raise AssertionError(
            f"Temporal leakage detected in split '{split.name}': "
            f"train max target_date ({train_max_target.date()}) > val min date ({val_min_date.date()})"
        )


def build_holdout_split(
    labeled_df: pd.DataFrame,
    holdout_days: int = HOLDOUT_DAYS,
    gap_days: int = CV_GAP_DAYS,
) -> tuple[pd.DataFrame, TimeSplit]:
    """Carve out the final holdout_days window with a strict gap_days buffer.

    Returns (pre_holdout_df, holdout_split) where pre_holdout_df only contains rows
    whose target_date <= holdout_start.
    """
    dates = pd.to_datetime(labeled_df["date"])
    max_date = dates.max()
    holdout_start = max_date - pd.Timedelta(days=holdout_days - 1)
    train_cutoff = holdout_start - pd.Timedelta(days=gap_days)

    train_mask = dates <= train_cutoff
    holdout_mask = (dates >= holdout_start) & (dates <= max_date)

    split = TimeSplit(
        name=f"holdout_{holdout_days}d",
        train_start=dates.loc[train_mask].min(),
        train_end=dates.loc[train_mask].max(),
        val_start=dates.loc[holdout_mask].min(),
        val_end=dates.loc[holdout_mask].max(),
        gap_days=gap_days,
        train_idx=labeled_df.index[train_mask],
        val_idx=labeled_df.index[holdout_mask],
    )
    assert_no_temporal_leakage(labeled_df, split)
    pre_holdout = labeled_df.loc[train_mask].copy()
    return pre_holdout, split


def build_walk_forward_splits(
    pool_df: pd.DataFrame,
    n_folds: int = CV_FOLDS,
    val_days: int = CV_VAL_DAYS,
    gap_days: int = CV_GAP_DAYS,
) -> list[TimeSplit]:
    """Construct expanding-window chronological CV splits with gap=gap_days."""
    dates = pd.to_datetime(pool_df["date"])
    pool_end = dates.max()
    splits: list[TimeSplit] = []

    for fold_num in range(n_folds, 0, -1):
        val_end = pool_end - pd.Timedelta(days=(fold_num - 1) * val_days)
        val_start = val_end - pd.Timedelta(days=val_days - 1)
        train_cutoff = val_start - pd.Timedelta(days=gap_days)

        train_mask = dates <= train_cutoff
        val_mask = (dates >= val_start) & (dates <= val_end)
        if train_mask.sum() < 100 or val_mask.sum() < 50:
            raise ValueError(
                f"Insufficient rows for walk-forward fold {n_folds - fold_num + 1}: "
                f"train={train_mask.sum()}, val={val_mask.sum()}"
            )

        split = TimeSplit(
            name=f"wf_fold_{n_folds - fold_num + 1}",
            train_start=dates.loc[train_mask].min(),
            train_end=dates.loc[train_mask].max(),
            val_start=dates.loc[val_mask].min(),
            val_end=dates.loc[val_mask].max(),
            gap_days=gap_days,
            train_idx=pool_df.index[train_mask],
            val_idx=pool_df.index[val_mask],
        )
        assert_no_temporal_leakage(pool_df, split)
        splits.append(split)

    return splits
