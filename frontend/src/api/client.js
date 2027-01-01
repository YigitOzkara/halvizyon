/**
 * Pure REST API client for HalVizyon v2.
 * Zero DOM dependencies — reusable across any JS/TS frontend framework.
 */

export class HalVizyonClient {
  /** @param {string} baseUrl */
  constructor(baseUrl = "") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  async _request(path, options = {}) {
    const resp = await fetch(`${this.baseUrl}${path}`, {
      ...options,
      headers: {
        Accept: "application/json",
        ...(options.headers || {}),
      },
    });
    const body = await resp.json().catch(() => null);
    if (!resp.ok) {
      const msg = body?.error?.message || `HTTP ${resp.status}`;
      const code = body?.error?.code || `HTTP_${resp.status}`;
      const err = new Error(`${code}: ${msg}`);
      err.code = code;
      err.status = resp.status;
      throw err;
    }
    return body;
  }

  getHealth(horizon = 7) {
    return this._request(`/api/v1/health?horizon=${encodeURIComponent(horizon)}`);
  }

  getProducts({ category = "", q = "", horizon = 7, showcase = false } = {}) {
    const qs = new URLSearchParams();
    qs.set("horizon", String(horizon));
    if (category) qs.set("category", category);
    if (q) qs.set("q", q);
    if (showcase) qs.set("showcase", "true");
    return this._request(`/api/v1/products?${qs.toString()}`);
  }

  getProductHistory(seriesId, days = 90, horizon = 7) {
    return this._request(
      `/api/v1/products/${encodeURIComponent(seriesId)}/history?days=${encodeURIComponent(days)}&horizon=${encodeURIComponent(horizon)}`
    );
  }

  getForecast(seriesId, horizon = 7) {
    return this._request(
      `/api/v1/forecasts/${encodeURIComponent(seriesId)}?horizon=${encodeURIComponent(horizon)}`
    );
  }

  getFactors(seriesId, horizon = 7) {
    return this._request(
      `/api/v1/forecasts/${encodeURIComponent(seriesId)}/factors?horizon=${encodeURIComponent(horizon)}`
    );
  }

  getMetrics() {
    return this._request("/api/v1/metrics");
  }

  refreshData() {
    return this._request("/api/refresh", { method: "POST" });
  }
}
