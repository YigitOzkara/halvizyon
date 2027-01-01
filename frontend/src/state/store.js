/**
 * Framework-agnostic headless state store for HalVizyon terminal.
 * Emits (state, meta) so presentation layer can perform targeted updates
 * without destroying Chart.js canvases during simulator typing.
 */

export function createStore(client) {
  const listeners = new Set();
  const state = {
    activeTab: "forecast", // "forecast" | "metrics"
    horizon: 7, // 7 | 14
    loading: false,
    initialLoad: true,
    refreshing: false,
    refreshMessage: null,
    refreshTone: "info", // "info" | "success"
    error: null,
    health: null,
    showcaseOnly: true,
    categoryFilter: "", // "" | "SEBZE" | "MEYVE" | "İTHAL"
    searchQuery: "",
    sortBy: "change_desc", // "change_desc" | "change_asc" | "price_desc" | "name_asc"
    products: [],
    selectedSeriesId: null,
    chartDays: 90, // 60 | 90
    showBand: true,
    simQuantity: 1000,
    history: null,
    factors: null,
    metrics: null,
    metricsCategory: "ALL", // "ALL" | "SEBZE" | "MEYVE" | "İTHAL"
    backtestDurablePct: 1.5,
    backtestPerishablePct: 5.0,
  };

  function _defaultBacktestCosts(horizon) {
    const bt = state.metrics?.horizons?.[String(horizon)]?.economic_backtest;
    if (bt && bt.default_durable_cost_pct != null && bt.default_perishable_cost_pct != null) {
      return {
        durablePct: Number(bt.default_durable_cost_pct),
        perishablePct: Number(bt.default_perishable_cost_pct),
      };
    }
    return horizon === 14
      ? { durablePct: 3.0, perishablePct: 10.0 }
      : { durablePct: 1.5, perishablePct: 5.0 };
  }

  function emit(reason = "full") {
    const snap = getState();
    for (const cb of listeners) cb(snap, reason);
  }

  function getState() {
    return { ...state };
  }

  function subscribe(cb) {
    listeners.add(cb);
    cb(getState(), "init");
    return () => listeners.delete(cb);
  }

  function _sortProducts(items) {
    const list = [...items];
    switch (state.sortBy) {
      case "change_asc":
        return list.sort((a, b) => a.expected_change_pct - b.expected_change_pct);
      case "price_desc":
        return list.sort((a, b) => b.current_price_tl - a.current_price_tl);
      case "name_asc":
        return list.sort((a, b) => a.mal_adi.localeCompare(b.mal_adi, "tr"));
      case "change_desc":
      default:
        return list.sort((a, b) => b.expected_change_pct - a.expected_change_pct);
    }
  }

  async function _loadSelectedDetails(seriesId) {
    if (!seriesId) {
      state.history = null;
      state.factors = null;
      return;
    }
    const [hist, fac] = await Promise.all([
      client.getProductHistory(seriesId, state.chartDays, state.horizon),
      client.getFactors(seriesId, state.horizon),
    ]);
    state.history = hist;
    state.factors = fac;
  }

  async function _loadProductsAndKeepSelection() {
    const prodRes = await client.getProducts({
      category: state.categoryFilter,
      q: state.searchQuery,
      horizon: state.horizon,
      showcase: state.showcaseOnly,
    });
    state.products = _sortProducts(prodRes.items || []);
    if (state.products.length === 0) {
      return;
    }
    if (!state.products.some((p) => p.series_id === state.selectedSeriesId)) {
      state.selectedSeriesId = state.products[0].series_id;
    }
    await _loadSelectedDetails(state.selectedSeriesId);
  }

  async function init() {
    state.loading = true;
    state.error = null;
    emit("full");
    try {
      const [health, metrics] = await Promise.all([
        client.getHealth(state.horizon),
        client.getMetrics(),
      ]);
      state.health = health;
      state.metrics = metrics;
      const defs = _defaultBacktestCosts(state.horizon);
      state.backtestDurablePct = defs.durablePct;
      state.backtestPerishablePct = defs.perishablePct;
      await _loadProductsAndKeepSelection();
    } catch (err) {
      state.error = err.message || String(err);
    } finally {
      state.loading = false;
      state.initialLoad = false;
      emit("full");
    }
  }

  async function setHorizon(horizon) {
    const h = Number(horizon);
    if (h === state.horizon || (h !== 7 && h !== 14)) return;
    state.horizon = h;
    const defs = _defaultBacktestCosts(h);
    state.backtestDurablePct = defs.durablePct;
    state.backtestPerishablePct = defs.perishablePct;
    state.loading = true;
    state.error = null;
    emit("full");
    try {
      state.health = await client.getHealth(state.horizon);
      await _loadProductsAndKeepSelection();
    } catch (err) {
      state.error = err.message || String(err);
    } finally {
      state.loading = false;
      emit("full");
    }
  }

  async function setFilters({ showcaseOnly, categoryFilter, searchQuery, sortBy }) {
    if (showcaseOnly !== undefined) state.showcaseOnly = showcaseOnly;
    if (categoryFilter !== undefined) state.categoryFilter = categoryFilter;
    if (searchQuery !== undefined) state.searchQuery = searchQuery;
    if (sortBy !== undefined) {
      state.sortBy = sortBy;
      state.products = _sortProducts(state.products);
      emit("full");
      return;
    }
    state.loading = true;
    state.error = null;
    emit("loading");
    try {
      await _loadProductsAndKeepSelection();
    } catch (err) {
      state.error = err.message || String(err);
    } finally {
      state.loading = false;
      emit("full");
    }
  }

  async function resetFilters() {
    state.categoryFilter = "";
    state.searchQuery = "";
    state.showcaseOnly = false;
    state.loading = true;
    state.error = null;
    emit("loading");
    try {
      await _loadProductsAndKeepSelection();
    } catch (err) {
      state.error = err.message || String(err);
    } finally {
      state.loading = false;
      emit("full");
    }
  }

  async function selectProduct(seriesId, ensureVisible = false) {
    state.selectedSeriesId = seriesId;
    if (ensureVisible && state.showcaseOnly && !state.products.some((p) => p.series_id === seriesId)) {
      state.showcaseOnly = false;
      state.categoryFilter = "";
      state.searchQuery = "";
    }
    state.loading = true;
    state.error = null;
    emit("loading");
    try {
      if (ensureVisible && state.products.every((p) => p.series_id !== seriesId)) {
        const prodRes = await client.getProducts({ horizon: state.horizon, showcase: false });
        state.products = _sortProducts(prodRes.items || []);
      }
      await _loadSelectedDetails(seriesId);
    } catch (err) {
      state.error = err.message || String(err);
    } finally {
      state.loading = false;
      emit("full");
    }
  }

  async function setChartDays(days) {
    const d = Number(days);
    if (d === state.chartDays) return;
    state.chartDays = d;
    if (!state.selectedSeriesId) return emit("full");
    state.loading = true;
    emit("loading");
    try {
      state.history = await client.getProductHistory(
        state.selectedSeriesId,
        state.chartDays,
        state.horizon
      );
    } catch (err) {
      state.error = err.message || String(err);
    } finally {
      state.loading = false;
      emit("full");
    }
  }

  function setShowBand(show) {
    state.showBand = Boolean(show);
    emit("chart");
  }

  function setSimQuantity(qty) {
    const n = Math.max(0, Number(qty) || 0);
    state.simQuantity = n;
    emit("sim");
  }

  function setTab(tab) {
    if (tab === state.activeTab) return;
    state.activeTab = tab;
    emit("full");
  }

  function setMetricsCategory(cat) {
    if (cat === state.metricsCategory) return;
    state.metricsCategory = cat;
    emit("full");
  }

  function _parseCostInput(rawVal) {
    if (rawVal === null || rawVal === undefined || String(rawVal).trim() === "") return 0;
    const n = Number(String(rawVal).trim().replace(",", "."));
    return Number.isFinite(n) ? Math.max(0, Math.min(30, n)) : 0;
  }

  function setBacktestCosts({ durablePct, perishablePct }) {
    if (durablePct !== undefined) {
      state.backtestDurablePct = _parseCostInput(durablePct);
    }
    if (perishablePct !== undefined) {
      state.backtestPerishablePct = _parseCostInput(perishablePct);
    }
    emit("backtest");
  }

  function resetBacktestCosts() {
    const defs = _defaultBacktestCosts(state.horizon);
    state.backtestDurablePct = defs.durablePct;
    state.backtestPerishablePct = defs.perishablePct;
    emit("backtest");
  }

  function clearError() {
    state.error = null;
    emit("full");
  }

  function dismissRefreshMessage() {
    state.refreshMessage = null;
    emit("full");
  }

  async function refreshData() {
    state.refreshing = true;
    state.refreshTone = "info";
    state.refreshMessage = "İzmir Hal ve makro veriler kontrol ediliyor...";
    state.error = null;
    emit("full");
    try {
      const res = await client.refreshData();
      const [health, metrics] = await Promise.all([
        client.getHealth(state.horizon),
        client.getMetrics(),
      ]);
      state.health = health;
      state.metrics = metrics;
      const defs = _defaultBacktestCosts(state.horizon);
      state.backtestDurablePct = defs.durablePct;
      state.backtestPerishablePct = defs.perishablePct;
      await _loadProductsAndKeepSelection();
      const newDays = res?.hal_refresh?.newly_fetched_200 ?? 0;
      state.refreshTone = "success";
      state.refreshMessage =
        newDays > 0
          ? `Bülten güncellendi (${res.data_max_date}) · ${newDays} yeni açık işlem günü eklendi.`
          : `Veri seti güncel (${res.data_max_date}) · Yeni açık işlem günü bulunmadı.`;
    } catch (err) {
      state.error = `Veri güncelleme hatası: ${err.message || err}`;
      state.refreshMessage = null;
    } finally {
      state.refreshing = false;
      emit("full");
    }
  }

  return {
    getState,
    subscribe,
    init,
    setHorizon,
    setFilters,
    resetFilters,
    selectProduct,
    setChartDays,
    setShowBand,
    setSimQuantity,
    setTab,
    setMetricsCategory,
    setBacktestCosts,
    resetBacktestCosts,
    clearError,
    dismissRefreshMessage,
    refreshData,
  };
}
