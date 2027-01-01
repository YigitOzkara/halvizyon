"""Leak-free empirical Bayes seasonal prior encoder fit strictly inside each fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ProductSeasonalEncoder(BaseEstimator, TransformerMixin):
    """Adds smoothed (series_id, month) and (category, month) mean 7d log-return priors."""

    def __init__(self, smoothing: float = 30.0, cat_smoothing: float = 50.0) -> None:
        self.smoothing = smoothing
        self.cat_smoothing = cat_smoothing

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "ProductSeasonalEncoder":
        y_arr = np.asarray(y, dtype="float64")
        valid = np.isfinite(y_arr)
        tmp = pd.DataFrame(
            {
                "series_id": X["series_id"].astype(str).to_numpy()[valid],
                "category": X["category"].astype(str).to_numpy()[valid],
                "month": pd.to_numeric(X["month"]).astype(int).to_numpy()[valid],
                "y": y_arr[valid],
            }
        )
        self.global_mean_ = float(tmp["y"].mean()) if len(tmp) else 0.0

        # Category-month empirical Bayes shrinkage toward global mean.
        cat_stats = tmp.groupby(["category", "month"])["y"].agg(["count", "mean"])
        cat_prior = (
            cat_stats["count"] * cat_stats["mean"] + self.cat_smoothing * self.global_mean_
        ) / (cat_stats["count"] + self.cat_smoothing)
        self.cat_month_map_ = cat_prior.to_dict()

        # Product-month empirical Bayes shrinkage toward category-month prior.
        pm_stats = tmp.groupby(["series_id", "category", "month"])["y"].agg(["count", "mean"]).reset_index()
        pm_map: dict[tuple[str, int], float] = {}
        for _, row in pm_stats.iterrows():
            cat_p = self.cat_month_map_.get((row["category"], int(row["month"])), self.global_mean_)
            shrunk = (row["count"] * row["mean"] + self.smoothing * cat_p) / (
                row["count"] + self.smoothing
            )
            pm_map[(row["series_id"], int(row["month"]))] = float(shrunk)
        self.prod_month_map_ = pm_map
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        s_ids = out["series_id"].astype(str).to_numpy()
        cats = out["category"].astype(str).to_numpy()
        months = pd.to_numeric(out["month"]).astype(int).to_numpy()

        cat_prior = np.array(
            [self.cat_month_map_.get((c, int(m)), self.global_mean_) for c, m in zip(cats, months)],
            dtype="float64",
        )
        prod_prior = np.array(
            [
                self.prod_month_map_.get((s, int(m)), cp)
                for s, m, cp in zip(s_ids, months, cat_prior)
            ],
            dtype="float64",
        )
        out["cat_month_prior"] = cat_prior
        out["prod_month_prior"] = prod_prior
        return out
