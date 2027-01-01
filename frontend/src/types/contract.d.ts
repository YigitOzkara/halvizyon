/**
 * HalVizyon API v2 TypeScript sözleşmesi (çok ufuklu 7g/14g, faktör katkısı, refresh).
 * docs/api_contract.md ve backend/app/schemas.py ile birebir uyumludur.
 */

export type ProductCategory = "SEBZE" | "MEYVE" | "İTHAL";
export type Horizon = 7 | 14;
export type SignalBadge = "AL" | "BEKLE" | "NOTR";

export interface ErrorEnvelope {
  error: {
    code: string;
    message: string;
  };
}

export interface MacroContext {
  usd_ret_1w: number | null;
  usd_ret_4w: number | null;
  diesel_ret_4w: number | null;
  tufe_mom: number | null;
  tufe_yoy: number | null;
}

export interface ProductSummary {
  series_id: string;
  mal_id: number;
  mal_adi: string;
  category: ProductCategory;
  birim: string;
  is_showcase: boolean;
  last_date: string;
  target_date: string;
  horizon_days: Horizon;
  current_price_tl: number;
  asgari_ucret: number;
  azami_ucret: number;
  pred_price_tl: number;
  pred_price_tl_7d: number;
  p10_price_tl: number;
  p90_price_tl: number;
  expected_change_pct: number;
  signal: SignalBadge;
}

export interface ProductListResponse {
  count: number;
  horizon_days: Horizon;
  items: ProductSummary[];
}

export interface HealthResponse {
  status: string;
  model_name: string | null;
  model_display_name: string | null;
  feature_set: string | null;
  horizon_days: Horizon;
  active_horizons: Horizon[];
  ensemble_weights: { w_lgbm?: number; w_ridge?: number };
  trained_at: string | null;
  data_max_date: string | null;
  serving_window_days: number | null;
  active_series_count: number | null;
  showcase_count: number | null;
  category_counts: Record<string, number>;
  signal_threshold_pct: number | null;
  top_gainer: ProductSummary | null;
  top_loser: ProductSummary | null;
  macro_summary: MacroContext;
}

export interface ForecastResponse {
  series_id: string;
  mal_id: number;
  mal_adi: string;
  category: ProductCategory;
  birim: string;
  is_showcase: boolean;
  as_of_date: string;
  target_date: string;
  horizon_days: Horizon;
  current_price_tl: number;
  asgari_ucret: number;
  azami_ucret: number;
  pred_log_return: number;
  pred_price_tl: number;
  p10_price_tl: number;
  p90_price_tl: number;
  expected_change_pct: number;
  signal: SignalBadge;
  model_name: string;
  model_display_name: string;
  feature_set: string;
  macro_context: MacroContext;
}

export interface FactorItem {
  key: "price_momentum" | "seasonality" | "usd" | "diesel" | "tufe";
  label: string;
  log_contribution: number;
  pct_impact: number;
}

export interface FactorAttributionResponse {
  series_id: string;
  mal_adi: string;
  category: ProductCategory;
  birim: string;
  as_of_date: string;
  target_date: string;
  horizon_days: Horizon;
  model_name: string;
  model_display_name: string;
  ensemble_weights: { w_lgbm?: number; w_ridge?: number };
  base_log_return: number;
  base_pct: number;
  pred_log_return: number;
  expected_change_pct: number;
  dominant_driver: string | null;
  dominant_impact_pct: number;
  factors: FactorItem[];
}

export interface HistoryPoint {
  date: string;
  asgari_ucret: number;
  ortalama_ucret: number;
  azami_ucret: number;
  pred_price_tl: number;
  p10_price_tl: number;
  p90_price_tl: number;
}

export interface ProductHistoryResponse {
  series_id: string;
  mal_adi: string;
  category: ProductCategory;
  birim: string;
  horizon_days: Horizon;
  points: HistoryPoint[];
  latest_forecast: ForecastResponse | null;
}

export interface RefreshResponse {
  status: string;
  data_max_date: string;
  serving_rows: number;
  active_series_count: number;
  hal_refresh: Record<string, unknown>;
  macro_refresh: Record<string, unknown>;
  clean_rows: number;
}

export interface PredictionDispersion {
  min_pct: number;
  p10_pct: number;
  median_pct: number;
  p90_pct: number;
  max_pct: number;
  mean_pct: number;
  std_pct: number;
  near_zero_share_pct: number;
}

export interface CategoryMetric {
  n_samples: number;
  mae_tl: number | null;
  rmse_tl: number | null;
  smape_pct: number | null;
  direction_accuracy_pct: number | null;
  direction_accuracy_incl_flat_pct: number | null;
  flat_rate_pct: number | null;
  pred_dispersion?: PredictionDispersion;
  p10_p90_coverage_pct?: number;
  p10_p90_mean_rel_width_pct?: number;
}

export interface MetricsResponse {
  trained_at: string | null;
  default_horizon: Horizon | null;
  horizons: Record<string, {
    horizon_days: number;
    gap_days: number;
    selected_model: Record<string, unknown>;
    tuning: Record<string, unknown>;
    splits: Record<string, unknown>;
    walk_forward_cv: Record<string, Record<"ALL" | ProductCategory, CategoryMetric>>;
    holdout: Record<string, Record<"ALL" | ProductCategory, CategoryMetric>>;
    interval_holdout_coverage: Record<"ALL" | ProductCategory, CategoryMetric>;
  }>;
  cleaning_audit: Record<string, unknown>;
}
