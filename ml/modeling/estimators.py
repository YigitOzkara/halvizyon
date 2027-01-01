"""Global Ridge, conditional-mean LightGBM (L2/Huber), Ensemble (+ Makro),
exact additive factor attribution, and conformalized p10-p90 interval wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.config import CATEGORIES, CV_GAP_DAYS
from ml.features.builder import CATEGORICAL_FEATURES, FACTOR_GROUPS, FACTOR_LABELS_TR
from ml.features.encoders import ProductSeasonalEncoder


def _split_num_cat(feature_cols: list[str]) -> tuple[list[str], list[str]]:
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_FEATURES]
    num_cols = [c for c in feature_cols if c not in CATEGORICAL_FEATURES]
    return num_cols, cat_cols


def _prepare_lgbm_frame(
    df: pd.DataFrame,
    feature_cols: list[str],
    categories_map: dict[str, list[str]],
) -> pd.DataFrame:
    out = df[feature_cols].copy()
    for col in CATEGORICAL_FEATURES:
        if col in out.columns:
            cats = categories_map[col]
            out[col] = pd.Categorical(out[col].astype(str), categories=cats)
    return out


class RidgeLogReturnModel:
    """Global Ridge regression with in-fold ProductSeasonalEncoder & exact linear attribution."""

    def __init__(self, feature_cols: list[str], alpha: float = 500.0, y_clip: float = 1.1) -> None:
        self.feature_cols = list(feature_cols)
        self.alpha = alpha
        self.y_clip = y_clip
        self.encoder_: ProductSeasonalEncoder | None = None
        self.pipeline_: Pipeline | None = None
        self.num_cols_: list[str] = []
        self.cat_cols_: list[str] = []
        self.cat_train_means_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RidgeLogReturnModel":
        y_arr = np.asarray(y, dtype="float64")
        y_fit = np.clip(y_arr, -self.y_clip, self.y_clip)

        self.encoder_ = ProductSeasonalEncoder(smoothing=30.0, cat_smoothing=50.0)
        X_enc = self.encoder_.fit_transform(X, y_fit)

        self.num_cols_, self.cat_cols_ = _split_num_cat(self.feature_cols)
        pre = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    self.num_cols_,
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                    self.cat_cols_,
                ),
            ]
        )
        self.pipeline_ = Pipeline([("pre", pre), ("ridge", Ridge(alpha=self.alpha))])
        self.pipeline_.fit(X_enc[self.feature_cols], y_fit)

        # Compute training mean contribution of each categorical block for centered attribution.
        self.cat_train_means_ = {}
        if self.cat_cols_:
            ohe = self.pipeline_.named_steps["pre"].named_transformers_["cat"]
            ridge = self.pipeline_.named_steps["ridge"]
            coef_cat = ridge.coef_[len(self.num_cols_) :]
            X_cat = ohe.transform(X_enc[self.cat_cols_])
            offset = 0
            for col_name, cats in zip(self.cat_cols_, ohe.categories_):
                width = len(cats)
                block_raw = np.asarray(X_cat[:, offset : offset + width].dot(coef_cat[offset : offset + width])).ravel()
                self.cat_train_means_[col_name] = float(np.mean(block_raw))
                offset += width
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.encoder_ is not None and self.pipeline_ is not None
        X_enc = self.encoder_.transform(X)
        pred = self.pipeline_.predict(X_enc[self.feature_cols])
        return np.clip(np.asarray(pred, dtype="float64"), -1.2, 1.2)

    def predict_feature_contributions(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Return (exact_per_feature_contrib_df, base_values) summing to unclipped Ridge prediction."""
        assert self.encoder_ is not None and self.pipeline_ is not None
        X_enc = self.encoder_.transform(X)
        pre = self.pipeline_.named_steps["pre"]
        ridge = self.pipeline_.named_steps["ridge"]

        n_num = len(self.num_cols_)
        coef_num = ridge.coef_[:n_num]
        Z_num = pre.named_transformers_["num"].transform(X_enc[self.num_cols_])
        contrib_data: dict[str, np.ndarray] = {}
        for j, col in enumerate(self.num_cols_):
            contrib_data[col] = np.asarray(Z_num[:, j] * coef_num[j], dtype="float64")

        base_shift = 0.0
        if self.cat_cols_:
            ohe = pre.named_transformers_["cat"]
            coef_cat = ridge.coef_[n_num:]
            X_cat = ohe.transform(X_enc[self.cat_cols_])
            offset = 0
            for col_name, cats in zip(self.cat_cols_, ohe.categories_):
                width = len(cats)
                raw_block = np.asarray(
                    X_cat[:, offset : offset + width].dot(coef_cat[offset : offset + width])
                ).ravel()
                mean_shift = self.cat_train_means_.get(col_name, 0.0)
                contrib_data[col_name] = raw_block - mean_shift
                base_shift += mean_shift
                offset += width

        contrib_df = pd.DataFrame(contrib_data, index=X.index)[self.feature_cols]
        base_vals = np.full(len(X), float(ridge.intercept_) + base_shift, dtype="float64")
        return contrib_df, base_vals


class LGBMLogReturnModel:
    """Conditional-mean (L2 / wide-Huber) LightGBM global model with exact TreeSHAP attribution."""

    def __init__(
        self,
        feature_cols: list[str],
        params: dict[str, Any] | None = None,
        y_clip: float = 1.2,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.params = dict(params or default_lgbm_l2_params())
        self.y_clip = y_clip
        self.encoder_: ProductSeasonalEncoder | None = None
        self.categories_map_: dict[str, list[str]] = {}
        self.model_: lgb.LGBMRegressor | None = None
        self.best_iteration_: int | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        dates: pd.Series | None = None,
        use_internal_early_stop: bool = True,
        gap_days: int = CV_GAP_DAYS,
    ) -> "LGBMLogReturnModel":
        y_arr = np.asarray(y, dtype="float64")
        y_fit = np.clip(y_arr, -self.y_clip, self.y_clip)

        self.categories_map_ = {
            col: sorted(X[col].astype(str).unique().tolist())
            for col in CATEGORICAL_FEATURES
            if col in self.feature_cols
        }

        if use_internal_early_stop and dates is not None and len(X) > 20000:
            d_ser = pd.to_datetime(dates)
            es_start = d_ser.max() - pd.Timedelta(days=60)
            tr_cutoff = es_start - pd.Timedelta(days=gap_days)
            tr_mask = (d_ser <= tr_cutoff).to_numpy()
            es_mask = (d_ser >= es_start).to_numpy()

            if tr_mask.sum() > 5000 and es_mask.sum() > 500:
                enc_es = ProductSeasonalEncoder(smoothing=30.0, cat_smoothing=50.0)
                X_tr_enc = enc_es.fit_transform(X.iloc[tr_mask], y_fit[tr_mask])
                X_es_enc = enc_es.transform(X.iloc[es_mask])

                X_tr_l = _prepare_lgbm_frame(X_tr_enc, self.feature_cols, self.categories_map_)
                X_es_l = _prepare_lgbm_frame(X_es_enc, self.feature_cols, self.categories_map_)

                es_model = lgb.LGBMRegressor(**self.params)
                es_model.fit(
                    X_tr_l,
                    y_fit[tr_mask],
                    eval_set=[(X_es_l, y_fit[es_mask])],
                    callbacks=[lgb.early_stopping(stopping_rounds=45, verbose=False)],
                )
                best_iter = max(60, int(es_model.best_iteration_ or self.params["n_estimators"]))
                self.best_iteration_ = best_iter

                self.encoder_ = ProductSeasonalEncoder(smoothing=30.0, cat_smoothing=50.0)
                X_full_enc = self.encoder_.fit_transform(X, y_fit)
                X_full_l = _prepare_lgbm_frame(X_full_enc, self.feature_cols, self.categories_map_)
                full_params = dict(self.params)
                full_params["n_estimators"] = best_iter
                self.model_ = lgb.LGBMRegressor(**full_params)
                self.model_.fit(X_full_l, y_fit)
                return self

        self.encoder_ = ProductSeasonalEncoder(smoothing=30.0, cat_smoothing=50.0)
        X_full_enc = self.encoder_.fit_transform(X, y_fit)
        X_full_l = _prepare_lgbm_frame(X_full_enc, self.feature_cols, self.categories_map_)
        self.model_ = lgb.LGBMRegressor(**self.params)
        self.model_.fit(X_full_l, y_fit)
        self.best_iteration_ = int(self.params["n_estimators"])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.encoder_ is not None and self.model_ is not None
        X_enc = self.encoder_.transform(X)
        X_l = _prepare_lgbm_frame(X_enc, self.feature_cols, self.categories_map_)
        pred = self.model_.predict(X_l)
        return np.clip(np.asarray(pred, dtype="float64"), -1.2, 1.2)

    def predict_feature_contributions(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Return (exact TreeSHAP feature contributions, base_values) summing to raw LGBM prediction."""
        assert self.encoder_ is not None and self.model_ is not None
        X_enc = self.encoder_.transform(X)
        X_l = _prepare_lgbm_frame(X_enc, self.feature_cols, self.categories_map_)
        contrib = np.asarray(self.model_.predict(X_l, pred_contrib=True), dtype="float64")
        contrib_df = pd.DataFrame(contrib[:, :-1], columns=self.feature_cols, index=X.index)
        base_vals = contrib[:, -1]
        return contrib_df, base_vals


class EnsembleLogReturnModel:
    """CV-weighted convex combination of Ridge (+ Makro) and LightGBM_L2 (+ Makro)."""

    def __init__(
        self,
        ridge_model: RidgeLogReturnModel,
        lgbm_model: LGBMLogReturnModel,
        w_lgbm: float,
    ) -> None:
        self.ridge_model = ridge_model
        self.lgbm_model = lgbm_model
        self.w_lgbm = float(np.clip(w_lgbm, 0.0, 1.0))
        self.w_ridge = 1.0 - self.w_lgbm
        self.feature_cols = list(lgbm_model.feature_cols)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p_r = self.ridge_model.predict(X)
        p_l = self.lgbm_model.predict(X)
        return np.clip(self.w_lgbm * p_l + self.w_ridge * p_r, -1.2, 1.2)

    def predict_feature_contributions(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        df_r, base_r = self.ridge_model.predict_feature_contributions(X)
        df_l, base_l = self.lgbm_model.predict_feature_contributions(X)
        blended_df = self.w_lgbm * df_l + self.w_ridge * df_r
        blended_base = self.w_lgbm * base_l + self.w_ridge * base_r
        return blended_df, blended_base


def optimize_ensemble_weight(
    eval_df: pd.DataFrame,
    oof_ridge: np.ndarray,
    oof_lgbm: np.ndarray,
) -> tuple[float, float]:
    """Find CV-optimal w_lgbm in [0, 1] minimizing TL-space RMSE."""
    p_cur = eval_df["current_price_tl"].to_numpy(dtype="float64")
    y_true = eval_df["target_log_return"].to_numpy(dtype="float64")
    actual_tl = p_cur * np.exp(y_true)

    grid = np.linspace(0.0, 1.0, 41)
    best_w = 0.5
    best_rmse = float("inf")
    scores = []
    for w in grid:
        y_mix = np.clip(w * oof_lgbm + (1.0 - w) * oof_ridge, -1.2, 1.2)
        pred_tl = p_cur * np.exp(y_mix)
        rmse = float(np.sqrt(np.mean((actual_tl - pred_tl) ** 2)))
        scores.append((float(w), rmse))
        if rmse < best_rmse:
            best_rmse = rmse
            best_w = float(w)

    # Keep interior diversity only when boundary weight is practically tied (<0.005 TL RMSE).
    if best_w == 0.0:
        for w, rmse in scores:
            if w >= 0.15 and rmse <= best_rmse + 0.005:
                return w, rmse
    elif best_w == 1.0:
        for w, rmse in reversed(scores):
            if w <= 0.85 and rmse <= best_rmse + 0.005:
                return w, rmse

    return round(best_w, 4), round(best_rmse, 4)


def summarize_factor_groups(
    contrib_df: pd.DataFrame,
    base_arr: np.ndarray,
    y_pred_arr: np.ndarray,
) -> list[dict[str, Any]]:
    """Aggregate exact per-feature log-return contributions into 5 domain factor groups."""
    out: list[dict[str, Any]] = []
    keys = ("price_momentum", "seasonality", "usd", "diesel", "tufe")
    group_cols = {k: [c for c in FACTOR_GROUPS[k] if c in contrib_df.columns] for k in keys}

    for i in range(len(contrib_df)):
        row = contrib_df.iloc[i]
        y_hat = float(y_pred_arr[i])
        base_log = float(base_arr[i])
        exp_chg_pct = (np.exp(y_hat) - 1.0) * 100.0
        scale = (exp_chg_pct / y_hat) if abs(y_hat) > 1e-7 else 100.0

        items = []
        for k in keys:
            cols = group_cols[k]
            log_val = float(row[cols].sum()) if cols else 0.0
            items.append(
                {
                    "key": k,
                    "label": FACTOR_LABELS_TR[k],
                    "log_contribution": round(log_val, 6),
                    "pct_impact": round(log_val * scale, 3),
                }
            )
        out.append(
            {
                "base_log": round(base_log, 6),
                "base_pct": round(base_log * scale, 3),
                "expected_change_pct": round(exp_chg_pct, 3),
                "factors": items,
            }
        )
    return out


def default_lgbm_l2_params() -> dict[str, Any]:
    """Conditional-mean L2 objective with gently relaxed regularization (non-collapsing)."""
    return {
        "objective": "regression",
        "max_depth": 5,
        "num_leaves": 27,
        "learning_rate": 0.035,
        "n_estimators": 500,
        "min_child_samples": 55,
        "reg_alpha": 1.0,
        "reg_lambda": 8.0,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "cat_smooth": 15.0,
        "min_data_per_group": 30,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }


def default_lgbm_huber_params() -> dict[str, Any]:
    """Wide-quadratic Huber objective (quasi-mean, robust to extreme spikes)."""
    return {
        "objective": "huber",
        "alpha": 0.60,
        "max_depth": 5,
        "num_leaves": 27,
        "learning_rate": 0.035,
        "n_estimators": 500,
        "min_child_samples": 55,
        "reg_alpha": 1.0,
        "reg_lambda": 8.0,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "cat_smooth": 15.0,
        "min_data_per_group": 30,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }


def _default_quantile_params(alpha: float) -> dict[str, Any]:
    return {
        "objective": "quantile",
        "alpha": alpha,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.03,
        "n_estimators": 350,
        "min_child_samples": 150,
        "reg_alpha": 5.0,
        "reg_lambda": 25.0,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "cat_smooth": 30.0,
        "min_data_per_group": 50,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }


@dataclass
class ConformalQuantileIntervalModel:
    """Shallow LightGBM quantile (p10/p90) with conformalized CQR calibration (~80% coverage).

    Modes:
    - "global": single non-negative global conformal pad across all categories.
    - "category_signed": finite-sample category-wise signed CQR pad (allows negative pad
      to shrink over-conservative intervals such as İTHAL while preserving ~80% coverage).
    """

    feature_cols: list[str]
    mode: str = "category_signed"
    q10_model: LGBMLogReturnModel | None = None
    q90_model: LGBMLogReturnModel | None = None
    conformal_pad_by_category: dict[str, float] = field(default_factory=dict)
    default_conformal_pad: float = 0.0
    empirical_q10_by_category: dict[str, float] = field(default_factory=dict)
    empirical_q90_by_category: dict[str, float] = field(default_factory=dict)

    def fit(
        self,
        train_df: pd.DataFrame,
        point_model: Any,
        cal_days: int = 120,
        gap_days: int = CV_GAP_DAYS,
    ) -> "ConformalQuantileIntervalModel":
        dates = pd.to_datetime(train_df["date"])
        max_date = dates.max()
        cal_start = max_date - pd.Timedelta(days=cal_days - 1)
        fit_cutoff = cal_start - pd.Timedelta(days=gap_days)

        fit_df = train_df.loc[dates <= fit_cutoff]
        cal_df = train_df.loc[dates >= cal_start]

        q10_cal = LGBMLogReturnModel(self.feature_cols, params=_default_quantile_params(0.10))
        q90_cal = LGBMLogReturnModel(self.feature_cols, params=_default_quantile_params(0.90))
        q10_cal.fit(fit_df, fit_df["target_log_return"], use_internal_early_stop=False, gap_days=gap_days)
        q90_cal.fit(fit_df, fit_df["target_log_return"], use_internal_early_stop=False, gap_days=gap_days)

        y_cal = cal_df["target_log_return"].to_numpy(dtype="float64")
        pred_lo = q10_cal.predict(cal_df)
        pred_hi = q90_cal.predict(cal_df)
        cats_cal = cal_df["category"].astype(str).to_numpy()

        # Signed CQR nonconformity score: positive if outside [q10, q90], negative if strictly inside
        scores = np.maximum(pred_lo - y_cal, y_cal - pred_hi)
        q_global = min(1.0, 0.80 * (1.0 + 1.0 / max(1, len(scores))))

        if self.mode == "global":
            global_pad = float(max(0.0, np.quantile(scores, q_global)))
            self.default_conformal_pad = global_pad
            self.conformal_pad_by_category = {cat: global_pad for cat in CATEGORIES}
        else:
            # Finite-sample category-wise signed CQR pad (can be negative to sharpen wide categories)
            self.default_conformal_pad = float(np.quantile(scores, q_global))
            self.conformal_pad_by_category = {}
            for cat in CATEGORIES:
                mask = cats_cal == cat
                n_cat = int(mask.sum())
                if n_cat >= 30:
                    q_cat = min(1.0, 0.80 * (1.0 + 1.0 / n_cat))
                    self.conformal_pad_by_category[cat] = float(np.quantile(scores[mask], q_cat))
                else:
                    self.conformal_pad_by_category[cat] = self.default_conformal_pad

        pt_cal_pred = point_model.predict(cal_df)
        resid_cal = y_cal - pt_cal_pred
        self.empirical_q10_by_category = {"ALL": float(np.quantile(resid_cal, 0.10))}
        self.empirical_q90_by_category = {"ALL": float(np.quantile(resid_cal, 0.90))}
        for cat in CATEGORIES:
            mask = cats_cal == cat
            if mask.sum() >= 30:
                self.empirical_q10_by_category[cat] = float(np.quantile(resid_cal[mask], 0.10))
                self.empirical_q90_by_category[cat] = float(np.quantile(resid_cal[mask], 0.90))

        self.q10_model = LGBMLogReturnModel(self.feature_cols, params=_default_quantile_params(0.10))
        self.q90_model = LGBMLogReturnModel(self.feature_cols, params=_default_quantile_params(0.90))
        self.q10_model.fit(train_df, train_df["target_log_return"], use_internal_early_stop=False, gap_days=gap_days)
        self.q90_model.fit(train_df, train_df["target_log_return"], use_internal_early_stop=False, gap_days=gap_days)
        return self

    def predict_interval(
        self,
        X: pd.DataFrame,
        y_point: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.q10_model is not None and self.q90_model is not None
        raw_lo = self.q10_model.predict(X)
        raw_hi = self.q90_model.predict(X)
        cats = X["category"].astype(str).to_numpy()
        pads = np.array(
            [self.conformal_pad_by_category.get(c, self.default_conformal_pad) for c in cats],
            dtype="float64",
        )
        lo = np.minimum(raw_lo - pads, y_point)
        hi = np.maximum(raw_hi + pads, y_point)
        return np.clip(lo, -1.5, 1.5), np.clip(hi, -1.5, 1.5)
