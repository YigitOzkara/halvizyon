/**
 * HalVizyon Editorial Commodity Terminal — View Binder
 * Consumes decoupled client.js + store.js + charts.js.
 * Preserves exact Ensemble weight sums (e.g. 52.5% / 47.5%, never 53% + 48% = 101%).
 */

import { HalVizyonClient } from "../api/client.js?v=20270101c";
import { createStore } from "../state/store.js?v=20270101c";
import { destroyAllCharts, renderFactorChart, renderPriceChart } from "./charts.js?v=20270101c";

const client = new HalVizyonClient("");
const store = createStore(client);
const root = document.getElementById("app");

const MODEL_LABELS = {
  a_naive_baseline: "Naive Baseline (Değişim Yok)",
  b_price_seasonality_ridge: "Ridge — Fiyat + Mevsim",
  b_price_seasonality_lgbm: "LightGBM L2/Huber — Fiyat + Mevsim",
  b_ensemble_price_seasonality: "Ensemble (Fiyat + Mevsim)",
  c_full_macro_ridge: "Ridge — Fiyat + Mevsim + Makro",
  c_full_macro_lgbm: "LightGBM L2/Huber — Fiyat + Mevsim + Makro",
  d_ensemble_macro: "Ensemble (+ Makro)",
};

const ICON_REFRESH = `<svg class="icon-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/><path d="M16 16h5v5"/></svg>`;
const ICON_SEARCH = `<svg class="icon-svg search-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>`;

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTL(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${Number(v).toLocaleString("tr-TR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}\u00A0₺`;
}

function fmtTLRange(lo, hi, digits = 2) {
  return `<span class="price-token">${fmtTL(lo, digits)}</span> – <span class="price-token">${fmtTL(hi, digits)}</span>`;
}

function fmtDec(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toLocaleString("tr-TR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtPct(v, digits = 2, showPlus = true) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  const abs = Math.abs(n);
  const formatted = abs.toLocaleString("tr-TR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  if (Number(abs.toFixed(digits)) === 0) return `%${formatted}`;
  if (n < 0) return `-%${formatted}`;
  return `${showPlus ? "+" : ""}%${formatted}`;
}

function fmtWeightNum(pct) {
  return Number.isInteger(pct)
    ? String(pct)
    : pct.toLocaleString("tr-TR", {
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
      });
}

/**
 * Formats ensemble weights so the displayed values always sum to exactly 100%
 * (fixes 0.525 / 0.475 rounding to 53% + 48% = 101%).
 */
function formatEnsembleWeights(weights) {
  if (weights?.w_lgbm == null || weights?.w_ridge == null) return "";
  const lgbmPct = Number((Number(weights.w_lgbm) * 100).toFixed(1));
  const ridgePct = Number((100 - lgbmPct).toFixed(1));
  return `%${fmtWeightNum(lgbmPct)} LGBM / %${fmtWeightNum(ridgePct)} Ridge`;
}

function signalClass(signal) {
  if (signal === "AL") return "al";
  if (signal === "BEKLE") return "bekle";
  return "notr";
}

function deltaToneClass(val) {
  if (val > 0.05) return "is-buy";
  if (val < -0.05) return "is-wait";
  return "is-neu";
}

function renderSignalStamp(signal) {
  const cls = signalClass(signal);
  const label = signal === "AL" ? "AL" : signal === "BEKLE" ? "BEKLE" : "NÖTR";
  return `<span class="sig-stamp ${cls}">${label}</span>`;
}

function renderMasthead(state) {
  const h = state.health;
  const weightText = formatEnsembleWeights(h?.ensemble_weights);
  return `
    <header class="masthead">
      <div class="masthead-inner">
        <div class="brand-block">
          <h1 class="brand-wordmark">HALVİZYON</h1>
          <span class="brand-divider" aria-hidden="true">|</span>
          <span class="brand-descriptor">İzmir Hal Emtia Terminali</span>
          ${
            h
              ? `<span class="masthead-meta">
                   <span class="meta-unit">Bülten <strong>${esc(h.data_max_date)}</strong></span>
                   <span class="meta-sep" aria-hidden="true">/</span>
                   <span class="meta-unit"><strong>${esc(h.model_display_name || "Ensemble (+Makro)")}</strong>${weightText ? ` · ${esc(weightText)}` : ""}</span>
                 </span>`
              : `<span class="masthead-meta">Bağlanıyor...</span>`
          }
        </div>
        <div class="masthead-actions">
          <nav class="nav-tabs" aria-label="Ana Görünümler">
            <button type="button" class="nav-tab ${state.activeTab === "forecast" ? "active" : ""}" data-tab="forecast" aria-current="${state.activeTab === "forecast" ? "page" : "false"}">Tahmin Terminali</button>
            <button type="button" class="nav-tab ${state.activeTab === "metrics" ? "active" : ""}" data-tab="metrics" aria-current="${state.activeTab === "metrics" ? "page" : "false"}">Model Doğrulama</button>
          </nav>
          <div class="control-group">
            <div class="seg-switch" role="group" aria-label="Tahmin Ufku">
              <button type="button" data-horizon="7" class="${state.horizon === 7 ? "active" : ""}" aria-pressed="${state.horizon === 7}">7G</button>
              <button type="button" data-horizon="14" class="${state.horizon === 14 ? "active" : ""}" aria-pressed="${state.horizon === 14}">14G</button>
            </div>
            <button type="button" id="refreshBtn" class="btn-refresh" ${state.refreshing ? "disabled" : ""}>
              <span class="${state.refreshing ? "is-spinning" : ""}">${ICON_REFRESH}</span>
              <span>${state.refreshing ? "Güncelleniyor" : "Veriyi Güncelle"}</span>
            </button>
          </div>
        </div>
      </div>
    </header>
  `;
}

function renderNoticeBar(state) {
  if (state.error) {
    return `
      <div class="notice-bar is-error" role="alert">
        <span>${esc(state.error)}</span>
        <div class="notice-actions">
          <button type="button" class="btn-secondary" id="retryBtn">Yeniden Dene</button>
          <button type="button" class="notice-close" id="closeErrorBtn" aria-label="Hata mesajını kapat">&times;</button>
        </div>
      </div>
    `;
  }
  if (state.refreshMessage) {
    const toneClass = state.refreshTone === "success" ? "is-success" : "is-info";
    return `
      <div class="notice-bar ${toneClass}" role="status" aria-live="polite">
        <span>${esc(state.refreshMessage)}</span>
        ${
          state.refreshing
            ? ""
            : `<button type="button" class="notice-close" id="closeNoticeBtn" aria-label="Bildirimi kapat">&times;</button>`
        }
      </div>
    `;
  }
  return "";
}

function renderLedgerStrip(state) {
  const h = state.health;
  if (!h) {
    return `
      <section class="ledger-strip" aria-label="Piyasa Özeti">
        <div class="ledger-cell"><div class="ledger-label">Piyasa Kapsamı</div><div class="ledger-value">—</div></div>
        <div class="ledger-cell"><div class="ledger-label">En Yüksek Artış</div><div class="ledger-value">—</div></div>
        <div class="ledger-cell"><div class="ledger-label">En Yüksek Düşüş</div><div class="ledger-value">—</div></div>
        <div class="ledger-cell"><div class="ledger-label">Makro Göstergeler</div><div class="ledger-value">—</div></div>
      </section>
    `;
  }
  const cc = h.category_counts || {};
  const g = h.top_gainer;
  const l = h.top_loser;
  const ms = h.macro_summary || {};
  return `
    <section class="ledger-strip" aria-label="Piyasa ve Makro Özeti">
      <div class="ledger-cell">
        <div class="ledger-label">Piyasa Kapsamı</div>
        <div class="ledger-value">${h.active_series_count ?? 0}</div>
        <div class="ledger-sub num">${cc.SEBZE ?? 0} Sebze · ${cc.MEYVE ?? 0} Meyve · ${cc["İTHAL"] ?? 0} İthal</div>
      </div>

      <button type="button" class="ledger-cell" data-pick-id="${esc(g?.series_id || "")}" title="Ürünü analiz panelinde aç">
        <div class="ledger-label">
          <span>En Yüksek Artış (${state.horizon}G)</span>
          <span class="ledger-action-hint">İncele</span>
        </div>
        <div class="ledger-value is-buy">${g ? fmtPct(g.expected_change_pct) : "—"}</div>
        <div class="ledger-sub num">${g ? `${esc(g.mal_adi)} · ${fmtTL(g.current_price_tl)} → ${fmtTL(g.pred_price_tl)}` : "—"}</div>
      </button>

      <button type="button" class="ledger-cell" data-pick-id="${esc(l?.series_id || "")}" title="Ürünü analiz panelinde aç">
        <div class="ledger-label">
          <span>En Yüksek Düşüş (${state.horizon}G)</span>
          <span class="ledger-action-hint">İncele</span>
        </div>
        <div class="ledger-value is-wait">${l ? fmtPct(l.expected_change_pct) : "—"}</div>
        <div class="ledger-sub num">${l ? `${esc(l.mal_adi)} · ${fmtTL(l.current_price_tl)} → ${fmtTL(l.pred_price_tl)}` : "—"}</div>
      </button>

      <div class="ledger-cell">
        <div class="ledger-label">Makro Göstergeler (Gecikmeli Resmi Seri)</div>
        <div class="macro-grid">
          <div class="macro-item">
            <span class="macro-key">USD 4H</span>
            <span class="macro-val">${ms.usd_ret_4w != null ? fmtPct(ms.usd_ret_4w * 100, 1) : "—"}</span>
          </div>
          <div class="macro-item">
            <span class="macro-key">Motorin 4H</span>
            <span class="macro-val">${ms.diesel_ret_4w != null ? fmtPct(ms.diesel_ret_4w * 100, 1) : "—"}</span>
          </div>
          <div class="macro-item">
            <span class="macro-key">TÜFE Aylık</span>
            <span class="macro-val">${ms.tufe_mom != null ? fmtPct(ms.tufe_mom * 100, 2, false) : "—"}</span>
          </div>
          <div class="macro-item">
            <span class="macro-key">TÜFE Yıllık</span>
            <span class="macro-val">${ms.tufe_yoy != null ? fmtPct(ms.tufe_yoy * 100, 1, false) : "—"}</span>
          </div>
        </div>
      </div>
    </section>
  `;
}

function renderSimulatorLedgerHtml(fc, qty) {
  const unit = fc.birim || "KG";
  const costNow = qty * fc.current_price_tl;
  const costPred = qty * fc.pred_price_tl;
  const costP10 = qty * fc.p10_price_tl;
  const costP90 = qty * fc.p90_price_tl;
  const diff = costPred - costNow;
  const diffCls = diff > 0 ? "is-buy" : diff < 0 ? "is-wait" : "";

  let verdictClass = "";
  let verdictText = `${fc.horizon_days} günlük beklenti yatay bantta. İhtiyaç bazlı kademeli alım uygundur.`;
  if (fc.signal === "AL") {
    verdictClass = "al";
    verdictText = `Artış beklentisi nedeniyle bugünden alım, ${qty.toLocaleString("tr-TR")} ${unit} için tahmini ${fmtTL(Math.abs(diff), 0)} maliyet avantajı sağlayabilir.`;
  } else if (fc.signal === "BEKLE") {
    verdictClass = "bekle";
    verdictText = `Düşüş beklentisi nedeniyle ${fc.horizon_days} gün beklemek, ${qty.toLocaleString("tr-TR")} ${unit} için tahmini ${fmtTL(Math.abs(diff), 0)} tasarruf sağlayabilir.`;
  }

  return `
    <table class="sim-ledger">
      <tbody>
        <tr>
          <th scope="row">Bugünkü spot maliyet</th>
          <td>${fmtTL(costNow, 0)}</td>
        </tr>
        <tr class="sim-total">
          <th scope="row">T+${fc.horizon_days}g tahmini maliyet</th>
          <td class="${diffCls}">${fmtTL(costPred, 0)}</td>
        </tr>
        <tr class="sim-total">
          <th scope="row">Beklenen fark (${fmtPct(fc.expected_change_pct)})</th>
          <td class="${diffCls}">${diff > 0 ? "+" : ""}${fmtTL(diff, 0)}</td>
        </tr>
        <tr class="sim-total">
          <th scope="row">p10–p90 maliyet aralığı</th>
          <td>${fmtTLRange(costP10, costP90, 0)}</td>
        </tr>
      </tbody>
    </table>
    <div class="sim-note ${verdictClass}">${verdictText}</div>
  `;
}

function renderSimulator(fc, qty) {
  if (!fc) return "";
  const unit = fc.birim || "KG";
  return `
    <div class="footer-pane">
      <h3 class="section-heading">Tedarik &amp; Maliyet Simülatörü</h3>
      <p class="footer-sub">${esc(fc.mal_adi)} için alım miktarı girin (${esc(unit)}).</p>
      <div class="sim-controls">
        <div class="sim-qty-group">
          <label for="simQtyInput" class="sr-only">Alım miktarı (${esc(unit)})</label>
          <input id="simQtyInput" class="sim-qty-input" type="number" min="0" step="50" value="${esc(qty)}" />
          <span class="sim-unit-tag">${esc(unit)}</span>
        </div>
        <div class="preset-group" role="group" aria-label="Hazır miktarlar">
          ${[100, 500, 1000, 5000]
            .map(
              (q) =>
                `<button type="button" class="preset-btn ${Number(qty) === q ? "active" : ""}" data-qty="${q}">${q.toLocaleString("tr-TR")}</button>`
            )
            .join("")}
        </div>
      </div>
      <div id="simulatorLedger">${renderSimulatorLedgerHtml(fc, qty)}</div>
    </div>
  `;
}

function findBestModelKeys(block, category) {
  const keys = Object.keys(MODEL_LABELS).filter((k) => block?.[k]?.[category]);
  if (!keys.length) return {};
  const minMae = Math.min(...keys.map((k) => block[k][category].mae_tl ?? Infinity));
  const minRmse = Math.min(...keys.map((k) => block[k][category].rmse_tl ?? Infinity));
  const minSmape = Math.min(...keys.map((k) => block[k][category].smape_pct ?? Infinity));
  const maxDir = Math.max(...keys.map((k) => block[k][category].direction_accuracy_pct ?? -Infinity));
  return { minMae, minRmse, minSmape, maxDir };
}

function renderMetricsTable(block, category, selectedModelKey = "d_ensemble_macro") {
  if (!block) return `<div class="state-empty"><div class="state-empty-sub">Metrik verisi bulunamadı.</div></div>`;
  const best = findBestModelKeys(block, category);

  const rows = Object.entries(MODEL_LABELS)
    .filter(([k]) => block[k]?.[category])
    .map(([k, label]) => {
      const m = block[k][category];
      const d = m.pred_dispersion || {};
      const isSelected = k === selectedModelKey;
      const isOtherEns =
        !isSelected && (k === "d_ensemble_macro" || k === "b_ensemble_price_seasonality");
      const rowCls = isSelected
        ? "is-ensemble"
        : isOtherEns
          ? "is-ensemble-nomacro"
          : k === "a_naive_baseline"
            ? "is-baseline"
            : "";
      const activeTag = isSelected ? ` <span class="storability-tag">· Aktif</span>` : "";
      const isBestMae = m.mae_tl !== null && m.mae_tl === best.minMae ? "is-best" : "";
      const isBestRmse = m.rmse_tl !== null && m.rmse_tl === best.minRmse ? "is-best" : "";
      const isBestSmape = m.smape_pct !== null && m.smape_pct === best.minSmape ? "is-best" : "";
      const isBestDir =
        m.direction_accuracy_pct !== null && m.direction_accuracy_pct === best.maxDir ? "is-best" : "";

      return `
        <tr class="${rowCls}">
          <td>${esc(label)}${activeTag}</td>
          <td class="num">${m.n_samples?.toLocaleString("tr-TR") ?? "—"}</td>
          <td class="num ${isBestMae}">${m.mae_tl !== null ? fmtDec(m.mae_tl, 3) : "—"}</td>
          <td class="num ${isBestRmse}">${m.rmse_tl !== null ? fmtDec(m.rmse_tl, 3) : "—"}</td>
          <td class="num ${isBestSmape}">${m.smape_pct !== null ? fmtDec(m.smape_pct, 3) : "—"}</td>
          <td class="num ${isBestDir}">${m.direction_accuracy_pct !== null ? fmtDec(m.direction_accuracy_pct, 2) : "—"}</td>
          <td class="num">${d.min_pct != null ? `${fmtPct(d.min_pct, 1, true)} / ${fmtPct(d.max_pct, 1, true)}` : "—"}</td>
          <td class="num">${d.std_pct != null ? fmtPct(d.std_pct, 2, false) : "—"}</td>
        </tr>
      `;
    })
    .join("");

  return `
    <div class="table-scroll">
      <table class="report-table">
        <thead>
          <tr>
            <th scope="col">Model / Özellik Seti</th>
            <th scope="col">N</th>
            <th scope="col">MAE (TL)</th>
            <th scope="col">RMSE (TL)</th>
            <th scope="col">sMAPE (%)</th>
            <th scope="col">Yön Doğr. (%)</th>
            <th scope="col">Min / Max (%)</th>
            <th scope="col">Std (%)</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function renderForecastWorkspace(state) {
  const h = state.health;
  const fc = state.history?.latest_forecast;
  const fac = state.factors;
  const thr = h?.signal_threshold_pct ?? (state.horizon === 14 ? 3 : 2);
  const thrStr = Number(thr).toLocaleString("tr-TR", { maximumFractionDigits: 1 });
  const fcDeltaCls = fc ? deltaToneClass(fc.expected_change_pct) : "";

  let listContent = "";
  if (state.initialLoad) {
    listContent = new Array(8).fill(`<div class="skeleton-line"></div>`).join("");
  } else if (!state.products.length) {
    listContent = `
      <div class="state-empty">
        <div class="state-empty-title">Eşleşen ürün bulunamadı</div>
        <div class="state-empty-sub">Arama terimini veya kategori filtresini değiştirin.</div>
        <button type="button" class="btn-secondary" id="resetFiltersBtn">${state.showcaseOnly ? "Tüm Ürünleri Göster" : "Filtreleri Sıfırla"}</button>
      </div>
    `;
  } else {
    listContent = state.products
      .map((p) => {
        const sel = p.series_id === state.selectedSeriesId ? "selected" : "";
        const dCls = deltaToneClass(p.expected_change_pct);
        return `
          <button type="button" class="watchlist-row ${sel}" data-series-id="${esc(p.series_id)}" aria-pressed="${p.series_id === state.selectedSeriesId}">
            <div class="wl-name-col">
              <div class="wl-name">${esc(p.mal_adi)}</div>
              <div class="wl-sub">${esc(p.category)} · ${esc(p.birim)}</div>
            </div>
            <div class="wl-price">${p.current_price_tl.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
            <div class="wl-delta ${dCls}">${fmtPct(p.expected_change_pct)}</div>
            <div class="wl-sig-cell">${renderSignalStamp(p.signal)}</div>
          </button>
        `;
      })
      .join("");
  }

  let analysisContent = "";
  if (state.initialLoad) {
    analysisContent = `
      <div class="state-empty" style="padding:80px 24px">
        <div class="state-empty-title">Veriler yükleniyor</div>
        <div class="state-empty-sub">İzmir Hal bülten geçmişi ve model tahminleri alınıyor...</div>
      </div>
    `;
  } else if (!fc) {
    analysisContent = `
      <div class="state-empty" style="padding:80px 24px">
        <div class="state-empty-title">Ürün seçilmedi</div>
        <div class="state-empty-sub">Analiz ve maliyet simülasyonu için sol listeden bir emtia seçin.</div>
      </div>
    `;
  } else {
    const baseText = fac
      ? `Sabit baz: ${fmtPct(fac.base_pct, 2)} · Net beklenti: ${fmtPct(fac.expected_change_pct, 2)}`
      : "";
    const minBand = Number(fc.asgari_ucret);
    const maxBand = Number(fc.azami_ucret);
    const spotVal = Number(fc.current_price_tl);
    const bandPosPct =
      Number.isFinite(minBand) && Number.isFinite(maxBand) && maxBand > minBand
        ? Math.max(0, Math.min(100, ((spotVal - minBand) / (maxBand - minBand)) * 100))
        : 50;
    const thresholdNote =
      fc.signal === "AL"
        ? `Eşik: +%${thrStr} · Alım lehine`
        : fc.signal === "BEKLE"
          ? `Eşik: -%${thrStr} · Bekleme lehine`
          : `Eşik: ±%${thrStr} · Yatay bant`;
    analysisContent = `
      <div class="commodity-header">
        <div>
          <div class="commodity-title-row">
            <h2 class="commodity-title">${esc(fc.mal_adi)}</h2>
            ${renderSignalStamp(fc.signal)}
          </div>
          <div class="commodity-meta">
            ${esc(fc.category)}<span class="sep">/</span>${esc(fc.birim)}<span class="sep">·</span>Baz <span class="mono">${esc(fc.as_of_date)}</span> → Hedef <span class="mono">${esc(fc.target_date)}</span> (+${fc.horizon_days} gün)
          </div>
        </div>
        <div class="hal-band-readout">
          <div class="hal-band-label">Günlük Hal Bandı (Asgari – Azami)</div>
          <div class="hal-band-val">${fmtTLRange(fc.asgari_ucret, fc.azami_ucret)}</div>
          <div class="hal-band-track" title="Güncel ortalama fiyatın günlük asgari–azami bandındaki konumu (%${Math.round(bandPosPct)})" aria-hidden="true">
            <span class="hal-band-fill" style="width:${bandPosPct.toFixed(1)}%"></span>
            <span class="hal-band-marker" style="left:${bandPosPct.toFixed(1)}%"></span>
          </div>
        </div>
      </div>

      <div class="readout-strip">
        <div class="readout-cell">
          <div class="readout-label">Güncel Ortalama</div>
          <div class="readout-val">${fmtTL(fc.current_price_tl)}</div>
          <div class="readout-note">${esc(fc.birim)} başına spot fiyat</div>
        </div>
        <div class="readout-cell">
          <div class="readout-label">T+${fc.horizon_days}G Nokta Tahmini</div>
          <div class="readout-val ${fcDeltaCls}">${fmtTL(fc.pred_price_tl)}</div>
          <div class="readout-note">${esc(fc.target_date)} hedefi</div>
        </div>
        <div class="readout-cell">
          <div class="readout-label">Beklenen Değişim</div>
          <div class="readout-val ${fcDeltaCls}">${fmtPct(fc.expected_change_pct)}</div>
          <div class="readout-note">${thresholdNote}</div>
        </div>
        <div class="readout-cell">
          <div class="readout-label">p10–p90 Olasılık Aralığı</div>
          <div class="readout-val is-compact">${fmtTLRange(fc.p10_price_tl, fc.p90_price_tl)}</div>
          <div class="readout-note">%80 hedefli kalibre bant</div>
        </div>
      </div>

      <div class="chart-section">
        <div class="section-bar">
          <h3 class="section-heading">Fiyat Seyri ve Projeksiyon (${state.chartDays} Gün + T+${fc.horizon_days}G)</h3>
          <div class="chart-controls">
            <label class="check-toggle">
              <input type="checkbox" id="bandToggle" ${state.showBand ? "checked" : ""} />
              p10–p90 Bandı
            </label>
            <div class="seg-switch" role="group" aria-label="Grafik Aralığı">
              <button type="button" data-days="60" class="${state.chartDays === 60 ? "active" : ""}" aria-pressed="${state.chartDays === 60}">60G</button>
              <button type="button" data-days="90" class="${state.chartDays === 90 ? "active" : ""}" aria-pressed="${state.chartDays === 90}">90G</button>
            </div>
          </div>
        </div>
        <div class="chart-legend-strip" aria-hidden="true">
          <span class="legend-item"><span class="swatch-solid"></span>Gerçekleşen Ort.</span>
          <span class="legend-item"><span class="swatch-dashed"></span>T+${fc.horizon_days}G Tahmin</span>
          ${state.showBand ? `<span class="legend-item"><span class="swatch-band"></span>p10–p90 Bandı</span>` : ""}
        </div>
        <div class="price-chart-wrap"><canvas id="priceChart" aria-label="${esc(fc.mal_adi)} fiyat ve tahmin grafiği"></canvas></div>
      </div>

      <div class="analysis-footer">
        <div class="footer-pane">
          <h3 class="section-heading">Tahmini Etkileyen Faktörler</h3>
          <p class="footer-sub">
            ${
              fac?.dominant_driver
                ? `Baskın etki: <strong>${esc(fac.dominant_driver)}</strong> (${fmtPct(fac.dominant_impact_pct, 2)} puan). TreeSHAP + Ridge katkıları.`
                : "Faktör katkıları yükleniyor..."
            }
          </p>
          <div class="factor-chart-wrap"><canvas id="factorChart" aria-label="${esc(fc.mal_adi)} faktör etki grafiği"></canvas></div>
          <div class="factor-footnote">
            <span>${esc(baseText)}</span>
            <span>Pozitif: yukarı baskı · Negatif: aşağı baskı</span>
          </div>
        </div>
        ${renderSimulator(fc, state.simQuantity)}
      </div>
    `;
  }

  return `
    <div class="terminal-grid">
      <aside class="watchlist-pane" aria-label="Ürün İzleme Listesi">
        <div class="watchlist-controls">
          <div class="scope-tabs" role="group" aria-label="Liste Kapsamı">
            <button type="button" data-showcase="true" class="${state.showcaseOnly ? "active" : ""}" aria-pressed="${state.showcaseOnly}">Vitrin (10)</button>
            <button type="button" data-showcase="false" class="${!state.showcaseOnly ? "active" : ""}" aria-pressed="${!state.showcaseOnly}">Tümü (${h?.active_series_count ?? 84})</button>
          </div>
          <div class="search-sort-row">
            <div class="search-wrap">
              ${ICON_SEARCH}
              <label for="searchInput" class="sr-only">Ürün ara</label>
              <input id="searchInput" class="search-input" type="search" placeholder="Ürün ara..." value="${esc(state.searchQuery)}" />
              ${state.searchQuery ? `<button type="button" class="search-clear" id="clearSearchBtn" aria-label="Aramayı temizle">&times;</button>` : ""}
            </div>
            <label for="sortSelect" class="sr-only">Sıralama</label>
            <select id="sortSelect" class="sort-select">
              <option value="change_desc" ${state.sortBy === "change_desc" ? "selected" : ""}>Artış ↓</option>
              <option value="change_asc" ${state.sortBy === "change_asc" ? "selected" : ""}>Düşüş ↑</option>
              <option value="price_desc" ${state.sortBy === "price_desc" ? "selected" : ""}>Fiyat ↓</option>
              <option value="name_asc" ${state.sortBy === "name_asc" ? "selected" : ""}>A–Z</option>
            </select>
          </div>
          <div class="cat-tabs" role="group" aria-label="Kategori Filtresi">
            ${["", "SEBZE", "MEYVE", "İTHAL"]
              .map(
                (c) =>
                  `<button type="button" class="cat-tab ${state.categoryFilter === c ? "active" : ""}" data-cat="${c}" aria-pressed="${state.categoryFilter === c}">${c || "Tümü"}</button>`
              )
              .join("")}
          </div>
        </div>
        <div class="watchlist-head" aria-hidden="true">
          <span>Emtia</span>
          <span class="al-r">Spot (₺)</span>
          <span class="al-r">${state.horizon}G (%)</span>
          <span class="al-c">Sinyal</span>
        </div>
        <div class="watchlist-body ${state.loading ? "is-loading-pane" : ""}">${listContent}</div>
        <div class="watchlist-footer">
          <span>${state.products.length} ürün gösteriliyor</span>
          <span>AL ≥ +%${thrStr} · BEKLE ≤ -%${thrStr}</span>
        </div>
      </aside>

      <section class="analysis-sheet ${state.loading && !state.initialLoad ? "is-loading-pane" : ""}" aria-label="Seçili Ürün Analizi">
        ${analysisContent}
      </section>
    </div>
  `;
}

function safeCostPct(v, fallback = 0) {
  if (v === null || v === undefined || String(v).trim() === "") return fallback;
  const n = Number(String(v).trim().replace(",", "."));
  return Number.isFinite(n) ? Math.max(0, Math.min(30, n)) : fallback;
}

function computeClientBacktest(bt, durablePct, perishablePct) {
  const prods = bt?.products || [];
  const dCost = safeCostPct(durablePct, 0);
  const pCost = safeCostPct(perishablePct, 0);
  let totWait = 0;
  let totEarly = 0;
  let totSig = 0;
  let totalAl = 0;
  let totalBadAl = 0;

  const rows = prods.map((p) => {
    const costPct = p.storability === "DAYANIKLI" ? dCost : pCost;
    const rate = costPct / 100;
    const wait = Number(p.sum_wait_cost_tl || 0);
    const earlyAll = Number(p.sum_spot_all_tl || 0) * (1 + rate);
    const alSpot = Number(p.sum_al_spot_tl || 0);
    const alTarget = Number(p.sum_al_target_tl || 0);
    const sig = wait - alTarget + alSpot * (1 + rate);
    const savWait = wait - sig;
    const savEarly = earlyAll - sig;
    const rets = p.al_realized_rets_pct || [];
    let badAl = 0;
    for (let i = 0; i < rets.length; i += 1) {
      if (rets[i] < costPct) badAl += 1;
    }

    totWait += wait;
    totEarly += earlyAll;
    totSig += sig;
    totalAl += Number(p.n_al || 0);
    totalBadAl += badAl;

    return {
      series_id: p.series_id,
      mal_adi: p.mal_adi,
      category: p.category,
      birim: p.birim,
      storability: p.storability,
      n_al: Number(p.n_al || 0),
      n_bad_al: badAl,
      savings_vs_wait_tl: savWait,
      savings_vs_wait_pct: wait > 0 ? (100 * savWait) / wait : 0,
      savings_vs_early_tl: savEarly,
    };
  });

  const sortedDesc = [...rows].sort((a, b) => b.savings_vs_wait_tl - a.savings_vs_wait_tl);
  const sortedAsc = [...rows].sort((a, b) => a.savings_vs_wait_tl - b.savings_vs_wait_tl);

  return {
    totWait,
    totEarly,
    totSig,
    savWaitTl: totWait - totSig,
    savWaitPct: totWait > 0 ? (100 * (totWait - totSig)) / totWait : 0,
    savEarlyTl: totEarly - totSig,
    savEarlyPct: totEarly > 0 ? (100 * (totEarly - totSig)) / totEarly : 0,
    totalAl,
    totalBadAl,
    badAlRatePct: totalAl > 0 ? (100 * totalBadAl) / totalAl : 0,
    topSavers: sortedDesc.slice(0, 5),
    topLosers: sortedAsc.slice(0, 5),
  };
}

function renderBacktestProductRows(rows) {
  if (!rows?.length) {
    return `<tr><td colspan="5" style="text-align:center;color:var(--ink-muted)">Kayıt yok</td></tr>`;
  }
  return rows
    .map((r) => {
      const cls = r.savings_vs_wait_tl > 0 ? "is-buy" : r.savings_vs_wait_tl < 0 ? "is-wait" : "";
      const sign = r.savings_vs_wait_tl > 0 ? "+" : "";
      const storLabel = r.storability === "DAYANIKLI" ? "Day." : "Has.";
      return `
        <tr>
          <td>${esc(r.mal_adi)} <span class="storability-tag">${storLabel}</span></td>
          <td class="num">${r.n_al}</td>
          <td class="num">${r.n_bad_al}</td>
          <td class="num ${cls}">${sign}${fmtTL(r.savings_vs_wait_tl, 0)}</td>
          <td class="num ${cls}">${fmtPct(r.savings_vs_wait_pct, 2, true)}</td>
        </tr>
      `;
    })
    .join("");
}

function renderBacktestResultsHtml(bt, horizon, durablePct, perishablePct) {
  if (!bt) {
    return `<div class="state-empty"><div class="state-empty-sub">Backtest verisi bulunamadı.</div></div>`;
  }
  const r = computeClientBacktest(bt, durablePct, perishablePct);
  const vsWaitCls = r.savWaitTl > 0 ? "is-buy" : r.savWaitTl < 0 ? "is-wait" : "";
  const vsEarlyCls = r.savEarlyTl > 0 ? "is-buy" : r.savEarlyTl < 0 ? "is-wait" : "";
  const btModelName = bt.active_model_display_name || "HalVizyon Sinyali";
  return `
    <div class="coverage-strip" style="margin-bottom:var(--space-3)">
      <div class="coverage-cell">
        <div class="coverage-cat">Strateji C vs A (Bekle)</div>
        <div class="coverage-val ${vsWaitCls}">${r.savWaitTl > 0 ? "+" : ""}${fmtTL(r.savWaitTl, 0)}</div>
        <div class="coverage-sub">${fmtPct(r.savWaitPct, 2, true)} net tasarruf</div>
      </div>
      <div class="coverage-cell">
        <div class="coverage-cat">Strateji C vs B (Erken Al)</div>
        <div class="coverage-val ${vsEarlyCls}">${r.savEarlyTl > 0 ? "+" : ""}${fmtTL(r.savEarlyTl, 0)}</div>
        <div class="coverage-sub">${fmtPct(r.savEarlyPct, 2, true)} net tasarruf</div>
      </div>
      <div class="coverage-cell">
        <div class="coverage-cat">Erken Alım (AL) Sayısı</div>
        <div class="coverage-val">${r.totalAl.toLocaleString("tr-TR")}</div>
        <div class="coverage-sub">Toplam ${bt.n_observations?.toLocaleString("tr-TR") ?? "—"} işlemden</div>
      </div>
      <div class="coverage-cell">
        <div class="coverage-cat">Gereksiz / Zararlı AL</div>
        <div class="coverage-val is-wait">${r.totalBadAl.toLocaleString("tr-TR")}</div>
        <div class="coverage-sub">Erken alımların ${fmtPct(r.badAlRatePct, 1, false)}'i</div>
      </div>
    </div>

    <div class="table-scroll" style="margin-bottom:var(--space-3)">
      <table class="report-table is-compact">
        <thead>
          <tr>
            <th scope="col">Strateji (500 kg / Ürün)</th>
            <th scope="col">Toplam Maliyet (TL)</th>
            <th scope="col">C Stratejisi Farkı (TL)</th>
            <th scope="col">C Tasarruf (%)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>A — Her Zaman Bekle (T+${horizon}g spot alım)</td>
            <td class="num">${fmtTL(r.totWait, 0)}</td>
            <td class="num ${vsWaitCls}">${r.savWaitTl > 0 ? "+" : ""}${fmtTL(r.savWaitTl, 0)}</td>
            <td class="num ${vsWaitCls}">${fmtPct(r.savWaitPct, 2, true)}</td>
          </tr>
          <tr>
            <td>B — Her Zaman Erken Al (T spot + fire/depolama)</td>
            <td class="num">${fmtTL(r.totEarly, 0)}</td>
            <td class="num ${vsEarlyCls}">${r.savEarlyTl > 0 ? "+" : ""}${fmtTL(r.savEarlyTl, 0)}</td>
            <td class="num ${vsEarlyCls}">${fmtPct(r.savEarlyPct, 2, true)}</td>
          </tr>
          <tr class="is-ensemble">
            <td>C — ${esc(btModelName)} (AL ise T, aksi hâlde T+${horizon}g)</td>
            <td class="num">${fmtTL(r.totSig, 0)}</td>
            <td class="num">—</td>
            <td class="num">—</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="eval-split-grid">
      <div class="eval-pane">
        <div class="eval-subhead">En Çok Tasarruf Sağlayan 5 Ürün (C vs A)</div>
        <div class="table-scroll">
          <table class="report-table is-compact">
            <thead>
              <tr>
                <th scope="col">Ürün</th>
                <th scope="col">AL</th>
                <th scope="col">Zar.</th>
                <th scope="col">Net Fark</th>
                <th scope="col">Oran</th>
              </tr>
            </thead>
            <tbody>${renderBacktestProductRows(r.topSavers)}</tbody>
          </table>
        </div>
      </div>
      <div class="eval-pane">
        <div class="eval-subhead">En Çok Zorlanan 5 Ürün (C vs A)</div>
        <div class="table-scroll">
          <table class="report-table is-compact">
            <thead>
              <tr>
                <th scope="col">Ürün</th>
                <th scope="col">AL</th>
                <th scope="col">Zar.</th>
                <th scope="col">Net Fark</th>
                <th scope="col">Oran</th>
              </tr>
            </thead>
            <tbody>${renderBacktestProductRows(r.topLosers)}</tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

function renderMetricsSheet(state) {
  const hKey = String(state.horizon);
  const hm = state.metrics?.horizons?.[hKey] || state.metrics;
  const cat = state.metricsCategory;
  const sel = hm?.selected_model || {};
  const selectedModelKey = sel?.name || "d_ensemble_macro";
  const weightText = formatEnsembleWeights(sel);
  const macroWeights = hm?.tuning?.ensemble_w_lgbm != null
    ? formatEnsembleWeights({
        w_lgbm: hm.tuning.ensemble_w_lgbm,
        w_ridge: hm.tuning.ensemble_w_ridge,
      })
    : "";
  const noMacroWeights = hm?.tuning?.ensemble_b_w_lgbm != null
    ? formatEnsembleWeights({
        w_lgbm: hm.tuning.ensemble_b_w_lgbm,
        w_ridge: hm.tuning.ensemble_b_w_ridge,
      })
    : "";
  const otherLabel =
    selectedModelKey === "b_ensemble_price_seasonality"
      ? `Ensemble (+ Makro): ${macroWeights}`
      : `Ensemble (Makrosuz): ${noMacroWeights}`;
  const covAll = hm?.interval_holdout_coverage || {};

  // Signal diagnostics & tail analysis blocks
  const sdMacro = hm?.signal_diagnostics?.holdout?.d_ensemble_macro?.[cat];
  const sdNoMacro = hm?.signal_diagnostics?.holdout?.b_ensemble_price_seasonality?.[cat];
  const sdActive = selectedModelKey === "b_ensemble_price_seasonality" ? sdNoMacro : sdMacro;
  const dirMacro = hm?.holdout?.d_ensemble_macro?.[cat]?.direction_accuracy_pct;
  const dirNoMacro = hm?.holdout?.b_ensemble_price_seasonality?.[cat]?.direction_accuracy_pct;
  const tailStratum = hm?.tail_analysis?.strata?.[cat];
  const tailModels = tailStratum?.models || {};
  const calCmp = hm?.interval_calibration_comparison;
  const bt = hm?.economic_backtest;

  const thrStr = Number(sdActive?.threshold_pct ?? (state.horizon === 14 ? 3 : 2)).toLocaleString("tr-TR", {
    maximumFractionDigits: 1,
  });

  const bestPairClass = (a, b) => {
    if (a == null || b == null) return ["", ""];
    if (a > b) return ["is-best", ""];
    if (b > a) return ["", "is-best"];
    return ["is-best", "is-best"];
  };

  let signalSectionHtml = "";
  if (sdActive && sdActive.n_samples > 0) {
    const cd = sdActive.class_distribution;
    const db = sdActive.direction_baselines;
    const alM = sdMacro?.al_signal;
    const alB = sdNoMacro?.al_signal;
    const [dirNoBest, dirMaBest] = bestPairClass(dirNoMacro, dirMacro);
    const [precNoBest, precMaBest] = bestPairClass(alB?.precision_pct, alM?.precision_pct);
    const [recNoBest, recMaBest] = bestPairClass(alB?.recall_pct, alM?.recall_pct);
    const [f1NoBest, f1MaBest] = bestPairClass(alB?.f1_pct, alM?.f1_pct);
    const tailOrder = [
      ["a_naive_baseline", "Naive Baseline"],
      ["b_ensemble_price_seasonality", "Ensemble (Makrosuz)"],
      ["d_ensemble_macro", "Ensemble (+ Makro)"],
    ].filter(([k]) => tailModels[k]);
    const minTailMae = Math.min(...tailOrder.map(([k]) => tailModels[k].mae_tl ?? Infinity));
    const minTailRmse = Math.min(...tailOrder.map(([k]) => tailModels[k].rmse_tl ?? Infinity));
    const maxTailRecall = Math.max(...tailOrder.map(([k]) => tailModels[k].al_recall_pct ?? -Infinity));

    signalSectionHtml = `
      <div class="metrics-section">
        <div class="metrics-section-head">
          <h3 class="metrics-section-title">Zam Sinyali (AL) Başarısı &amp; Ani Zam (Üst %10) Performansı — ${esc(cat === "ALL" ? "TÜMÜ" : cat)}</h3>
          <span class="metrics-section-note">Holdout Test (Son 120 Gün) · Eşik: ±%${thrStr}</span>
        </div>
        <div class="eval-split-grid">
          <div class="eval-pane">
            <div class="eval-subhead">Gerçek Sınıf Dağılımı ve Yön Baz Çizgileri</div>
            <div class="mini-stat-strip">
              <div class="mini-stat">
                <span class="mini-stat-key">Artış (&gt;+%${thrStr})</span>
                <span class="mini-stat-val is-buy">${fmtPct(cd.up_pct, 1, false)}</span>
                <span class="mini-stat-sub">${cd.up_count.toLocaleString("tr-TR")} gün</span>
              </div>
              <div class="mini-stat">
                <span class="mini-stat-key">Sabit (±%${thrStr})</span>
                <span class="mini-stat-val">${fmtPct(cd.flat_pct, 1, false)}</span>
                <span class="mini-stat-sub">${cd.flat_count.toLocaleString("tr-TR")} gün</span>
              </div>
              <div class="mini-stat">
                <span class="mini-stat-key">Düşüş (&lt;-%${thrStr})</span>
                <span class="mini-stat-val is-wait">${fmtPct(cd.down_pct, 1, false)}</span>
                <span class="mini-stat-sub">${cd.down_count.toLocaleString("tr-TR")} gün</span>
              </div>
            </div>
            <div class="table-scroll">
              <table class="report-table is-compact">
                <thead>
                  <tr>
                    <th scope="col">Ölçüt</th>
                    <th scope="col">Ens. (Makrosuz)${selectedModelKey === "b_ensemble_price_seasonality" ? " · Aktif" : ""}</th>
                    <th scope="col">Ens. (+ Makro)${selectedModelKey === "d_ensemble_macro" ? " · Aktif" : ""}</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Yön Bazı: Her Zaman Artacak</td>
                    <td class="num">${fmtPct(db.always_up_dir_acc_pct, 2, false)}</td>
                    <td class="num">${fmtPct(db.always_up_dir_acc_pct, 2, false)}</td>
                  </tr>
                  <tr>
                    <td>Yön Bazı: Çoğunluk (${db.majority_direction_class === "UP" ? "Artış" : "Düşüş"})</td>
                    <td class="num">${fmtPct(db.majority_direction_acc_pct, 2, false)}</td>
                    <td class="num">${fmtPct(db.majority_direction_acc_pct, 2, false)}</td>
                  </tr>
                  <tr>
                    <td>Model Yön Doğruluğu (Non-flat)</td>
                    <td class="num ${dirNoBest}">${dirNoMacro != null ? fmtPct(dirNoMacro, 2, false) : "—"}</td>
                    <td class="num ${dirMaBest}">${dirMacro != null ? fmtPct(dirMacro, 2, false) : "—"}</td>
                  </tr>
                  <tr>
                    <td>AL Precision (İsabet)</td>
                    <td class="num ${precNoBest}">${alB?.precision_pct != null ? fmtPct(alB.precision_pct, 2, false) : "—"}</td>
                    <td class="num ${precMaBest}">${alM?.precision_pct != null ? fmtPct(alM.precision_pct, 2, false) : "—"}</td>
                  </tr>
                  <tr>
                    <td>AL Recall (Zam Yakalama)</td>
                    <td class="num ${recNoBest}">${alB?.recall_pct != null ? fmtPct(alB.recall_pct, 2, false) : "—"}</td>
                    <td class="num ${recMaBest}">${alM?.recall_pct != null ? fmtPct(alM.recall_pct, 2, false) : "—"}</td>
                  </tr>
                  <tr>
                    <td>AL F1 Skoru</td>
                    <td class="num ${f1NoBest}">${alB?.f1_pct != null ? fmtPct(alB.f1_pct, 2, false) : "—"}</td>
                    <td class="num ${f1MaBest}">${alM?.f1_pct != null ? fmtPct(alM.f1_pct, 2, false) : "—"}</td>
                  </tr>
                  <tr>
                    <td>Doğru Alarm (TP) / Yanlış Alarm (FP)</td>
                    <td class="num">${alB ? `${alB.tp.toLocaleString("tr-TR")} / ${alB.fp.toLocaleString("tr-TR")}` : "—"}</td>
                    <td class="num">${alM ? `${alM.tp.toLocaleString("tr-TR")} / ${alM.fp.toLocaleString("tr-TR")}` : "—"}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div class="eval-pane">
            <div class="eval-subhead">
              Ani Zam Günleri (Üst %${fmtDec(hm?.tail_analysis?.top_pct ?? 10, 0)} · N=${tailStratum?.n_samples?.toLocaleString("tr-TR") ?? "—"})
            </div>
            <div class="mini-stat-strip is-two">
              <div class="mini-stat">
                <span class="mini-stat-key">Üst %10 Giriş Eşiği</span>
                <span class="mini-stat-val is-buy">${tailStratum ? fmtPct(tailStratum.cutoff_chg_pct, 2, true) : "—"}</span>
                <span class="mini-stat-sub">En sert artış dilimi</span>
              </div>
              <div class="mini-stat">
                <span class="mini-stat-key">Ort. Gerçek Artış</span>
                <span class="mini-stat-val is-buy">${tailStratum ? fmtPct(tailStratum.mean_actual_chg_pct, 2, true) : "—"}</span>
                <span class="mini-stat-sub">${state.horizon}g gerçekleşen ortalama</span>
              </div>
            </div>
            <div class="table-scroll">
              <table class="report-table is-compact">
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">MAE</th>
                    <th scope="col">RMSE</th>
                    <th scope="col">AL Recall</th>
                    <th scope="col">Poz. Yön</th>
                  </tr>
                </thead>
                <tbody>
                  ${tailOrder
                    .map(([k, lbl]) => {
                      const tm = tailModels[k];
                      const isSel = k === selectedModelKey;
                      const isOtherEns =
                        !isSel && (k === "d_ensemble_macro" || k === "b_ensemble_price_seasonality");
                      const rCls = isSel
                        ? "is-ensemble"
                        : isOtherEns
                          ? "is-ensemble-nomacro"
                          : "is-baseline";
                      return `
                        <tr class="${rCls}">
                          <td>${lbl}</td>
                          <td class="num ${tm.mae_tl === minTailMae ? "is-best" : ""}">${fmtDec(tm.mae_tl, 2)}</td>
                          <td class="num ${tm.rmse_tl === minTailRmse ? "is-best" : ""}">${fmtDec(tm.rmse_tl, 2)}</td>
                          <td class="num ${tm.al_recall_pct === maxTailRecall ? "is-best" : ""}">${fmtPct(tm.al_recall_pct, 1, false)}</td>
                          <td class="num">${fmtPct(tm.positive_direction_recall_pct, 1, false)}</td>
                        </tr>
                      `;
                    })
                    .join("")}
                </tbody>
              </table>
            </div>
            <div class="formula-note" style="margin-top:8px">
              Ani zam diliminde Naive Baseline her zaman %0 değişim öngördüğü için AL Recall %0,0 kalır.
            </div>
          </div>
        </div>
      </div>
    `;
  }

  let backtestSectionHtml = "";
  if (bt) {
    const durCount = bt.storability_counts?.DAYANIKLI ?? 0;
    const perCount = bt.storability_counts?.HASSAS ?? 0;
    const totalActiveBt = bt.n_products ?? durCount + perCount;
    const defDur = bt.default_durable_cost_pct ?? (state.horizon === 14 ? 3.0 : 1.5);
    const defPer = bt.default_perishable_cost_pct ?? (state.horizon === 14 ? 10.0 : 5.0);
    const durVal = safeCostPct(state.backtestDurablePct, defDur);
    const perVal = safeCostPct(state.backtestPerishablePct, defPer);
    backtestSectionHtml = `
      <div class="metrics-section">
        <div class="metrics-section-head">
          <div>
            <h3 class="metrics-section-title">500 kg Alım Stratejisi Backtesti (Holdout — Son 120 Gün)</h3>
            <span class="metrics-section-note">
              ${totalActiveBt} aktif ürün (${durCount} Dayanıklı · ${perCount} Hassas) · Aktif model: <strong>${esc(bt.active_model_display_name || sel.display_name || "HalVizyon")}</strong>
            </span>
          </div>
          <div class="backtest-controls">
            <label class="bt-field">
              <span>Dayanıklı fire (%)</span>
              <input id="btDurableInput" class="backtest-input" type="number" min="0" max="30" step="0.5" value="${durVal}" />
            </label>
            <label class="bt-field">
              <span>Hassas fire (%)</span>
              <input id="btPerishableInput" class="backtest-input" type="number" min="0" max="30" step="0.5" value="${perVal}" />
            </label>
            <button type="button" id="btResetBtn" class="btn-secondary">Varsayılan</button>
          </div>
        </div>
        <div id="backtestResults">
          ${renderBacktestResultsHtml(bt, state.horizon, durVal, perVal)}
        </div>
      </div>
    `;
  }

  let calCompareHtml = "";
  if (calCmp?.global_conformal && calCmp?.category_conformal_cqr) {
    const gHo = calCmp.global_conformal.holdout || {};
    const cHo = calCmp.category_conformal_cqr.holdout || {};
    const gPads = calCmp.global_conformal.pad_by_category || {};
    const cPads = calCmp.category_conformal_cqr.pad_by_category || {};
    const fmtPad = (v) => {
      if (v === undefined || v === null) return "—";
      const n = Number(v);
      const abs = Math.abs(n).toLocaleString("tr-TR", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
      return n > 0 ? `+${abs}` : n < 0 ? `-${abs}` : abs;
    };
    calCompareHtml = `
      <div class="table-scroll" style="margin-top:var(--space-3)">
        <table class="report-table is-compact">
          <thead>
            <tr>
              <th scope="col">Kategori</th>
              <th scope="col">Global Kaps.</th>
              <th scope="col">Global Genişlik</th>
              <th scope="col">Global Pad</th>
              <th scope="col">Kat. CQR Kaps.</th>
              <th scope="col">Kat. CQR Genişlik</th>
              <th scope="col">Kat. CQR Pad</th>
            </tr>
          </thead>
          <tbody>
            ${["ALL", "SEBZE", "MEYVE", "İTHAL"]
              .map((c) => {
                const gm = gHo[c] || {};
                const cm = cHo[c] || {};
                const cls = c === cat ? "is-ensemble" : "";
                return `
                  <tr class="${cls}">
                    <td>${c === "ALL" ? "GENEL (TÜMÜ)" : c}</td>
                    <td class="num">${gm.p10_p90_coverage_pct != null ? fmtPct(gm.p10_p90_coverage_pct, 2, false) : "—"}</td>
                    <td class="num">${gm.p10_p90_mean_rel_width_pct != null ? fmtPct(gm.p10_p90_mean_rel_width_pct, 2, false) : "—"}</td>
                    <td class="num">${fmtPad(gPads[c])}</td>
                    <td class="num">${cm.p10_p90_coverage_pct != null ? fmtPct(cm.p10_p90_coverage_pct, 2, false) : "—"}</td>
                    <td class="num is-best">${cm.p10_p90_mean_rel_width_pct != null ? fmtPct(cm.p10_p90_mean_rel_width_pct, 2, false) : "—"}</td>
                    <td class="num">${fmtPad(cPads[c])}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  return `
    <section class="metrics-sheet" aria-label="Model Ablasyon ve Doğrulama Raporu">
      <div class="metrics-header">
        <div>
          <h2 class="metrics-title">Model Ablasyon ve Doğrulama Raporu — ${state.horizon} Günlük Ufuk</h2>
          <div class="metrics-subtitle">
            Zaman sızıntısız ayrım (gap=${hm?.gap_days ?? state.horizon} gün) · Seçim ölçütü: <strong>yalnızca Walk-Forward CV RMSE (TL)</strong> ·
            Aktif: <strong>${esc(sel.display_name || "—")}${weightText ? ` (${esc(weightText)})` : ""}</strong>${(macroWeights || noMacroWeights) ? ` · ${esc(otherLabel)}` : ""}
          </div>
        </div>
        <div class="seg-switch" role="group" aria-label="Kategori Kırılımı">
          ${["ALL", "SEBZE", "MEYVE", "İTHAL"]
            .map(
              (c) =>
                `<button type="button" data-mcat="${c}" class="${cat === c ? "active" : ""}" aria-pressed="${cat === c}">${c === "ALL" ? "TÜMÜ" : c}</button>`
            )
            .join("")}
        </div>
      </div>

      <div class="metrics-section">
        <div class="metrics-section-head">
          <h3 class="metrics-section-title">Walk-Forward Çapraz Doğrulama (${esc(cat === "ALL" ? "TÜMÜ" : cat)})</h3>
          <span class="metrics-section-note">5 genişleyen kronolojik katman · Altı çizili = sütunun en iyisi</span>
        </div>
        ${renderMetricsTable(hm?.walk_forward_cv, cat, selectedModelKey)}
        <div class="mobile-scroll-hint">Tüm sütunlar için tabloyu yana kaydırın →</div>
      </div>

      <div class="metrics-section">
        <div class="metrics-section-head">
          <h3 class="metrics-section-title">Holdout Test Performansı — Son 120 Gün (${esc(cat === "ALL" ? "TÜMÜ" : cat)})</h3>
          <span class="metrics-section-note">${esc(hm?.splits?.holdout?.val_range || "")} · Yalnızca raporlama amaçlı</span>
        </div>
        ${renderMetricsTable(hm?.holdout, cat, selectedModelKey)}
        <div class="mobile-scroll-hint">Tüm sütunlar için tabloyu yana kaydırın →</div>
      </div>

      ${signalSectionHtml}

      ${backtestSectionHtml}

      <div class="metrics-section">
        <div class="metrics-section-head">
          <h3 class="metrics-section-title">Kalibre p10–p90 Tahmin Aralığı Kapsamı &amp; Keskinlik (Holdout)</h3>
          <span class="metrics-section-note">Hedef nominal kapsama: %80,0 · Kategori Bazlı Signed CQR</span>
        </div>
        <div class="formula-note" style="margin-bottom:var(--space-2)">
          Göreli Bant Genişliği Formülü: <code>ort((p90 − p10) / spot_fiyat) × 100</code>.
          ${esc(calCmp?.calibration_note || "Her iki yöntem yalnızca eğitim/CV içi kalibrasyon diliminde ayarlanır.")}
        </div>
        <div class="coverage-strip">
          ${["ALL", "SEBZE", "MEYVE", "İTHAL"]
            .map((c) => {
              const cm = covAll[c] || {};
              return `
                <div class="coverage-cell ${cat === c ? "is-active" : ""}">
                  <div class="coverage-cat">${c === "ALL" ? "GENEL (TÜMÜ)" : c}</div>
                  <div class="coverage-val">${cm.p10_p90_coverage_pct != null ? fmtPct(cm.p10_p90_coverage_pct, 2, false) : "—"}</div>
                  <div class="coverage-sub">Genişlik: ${cm.p10_p90_mean_rel_width_pct != null ? fmtPct(cm.p10_p90_mean_rel_width_pct, 1, false) : "—"} · N=${cm.n_samples?.toLocaleString("tr-TR") ?? "—"}</div>
                </div>
              `;
            })
            .join("")}
        </div>
        ${calCompareHtml}
        <div class="mobile-scroll-hint">Tüm sütunlar için tabloyu yana kaydırın →</div>
      </div>
    </section>
  `;
}

function wireEvents() {
  root.querySelectorAll("button[data-horizon]").forEach((btn) =>
    btn.addEventListener("click", () => store.setHorizon(Number(btn.dataset.horizon)))
  );
  root.querySelectorAll("button[data-tab]").forEach((btn) =>
    btn.addEventListener("click", () => store.setTab(btn.dataset.tab))
  );
  root.querySelectorAll("button[data-showcase]").forEach((btn) =>
    btn.addEventListener("click", () =>
      store.setFilters({ showcaseOnly: btn.dataset.showcase === "true" })
    )
  );
  root.querySelectorAll("button[data-cat]").forEach((btn) =>
    btn.addEventListener("click", () => store.setFilters({ categoryFilter: btn.dataset.cat }))
  );
  root.querySelectorAll("button[data-series-id]").forEach((btn) =>
    btn.addEventListener("click", () => store.selectProduct(btn.dataset.seriesId))
  );
  root.querySelectorAll("[data-pick-id]").forEach((el) => {
    const sid = el.dataset.pickId;
    if (sid) el.addEventListener("click", () => store.selectProduct(sid, true));
  });
  root.querySelectorAll("button[data-days]").forEach((btn) =>
    btn.addEventListener("click", () => store.setChartDays(Number(btn.dataset.days)))
  );
  root.querySelectorAll("button[data-mcat]").forEach((btn) =>
    btn.addEventListener("click", () => store.setMetricsCategory(btn.dataset.mcat))
  );
  root.querySelectorAll("button[data-qty]").forEach((btn) =>
    btn.addEventListener("click", () => store.setSimQuantity(Number(btn.dataset.qty)))
  );

  const refreshBtn = document.getElementById("refreshBtn");
  if (refreshBtn) refreshBtn.addEventListener("click", () => store.refreshData());

  const retryBtn = document.getElementById("retryBtn");
  if (retryBtn) retryBtn.addEventListener("click", () => store.init());

  const closeErrorBtn = document.getElementById("closeErrorBtn");
  if (closeErrorBtn) closeErrorBtn.addEventListener("click", () => store.clearError());

  const closeNoticeBtn = document.getElementById("closeNoticeBtn");
  if (closeNoticeBtn) closeNoticeBtn.addEventListener("click", () => store.dismissRefreshMessage());

  const resetFiltersBtn = document.getElementById("resetFiltersBtn");
  if (resetFiltersBtn) resetFiltersBtn.addEventListener("click", () => store.resetFilters());

  const clearSearchBtn = document.getElementById("clearSearchBtn");
  if (clearSearchBtn) {
    clearSearchBtn.addEventListener("click", () => store.setFilters({ searchQuery: "" }));
  }

  const bandToggle = document.getElementById("bandToggle");
  if (bandToggle) bandToggle.addEventListener("change", (e) => store.setShowBand(e.target.checked));

  const sortSelect = document.getElementById("sortSelect");
  if (sortSelect) {
    sortSelect.addEventListener("change", (e) => store.setFilters({ sortBy: e.target.value }));
  }

  const searchInput = document.getElementById("searchInput");
  if (searchInput) {
    let t = null;
    searchInput.addEventListener("input", (e) => {
      clearTimeout(t);
      t = setTimeout(() => store.setFilters({ searchQuery: e.target.value }), 220);
    });
  }

  const simQtyInput = document.getElementById("simQtyInput");
  if (simQtyInput) {
    simQtyInput.addEventListener("input", (e) => store.setSimQuantity(e.target.value));
  }

  const btDurableInput = document.getElementById("btDurableInput");
  if (btDurableInput) {
    btDurableInput.addEventListener("input", (e) =>
      store.setBacktestCosts({ durablePct: e.target.value })
    );
  }
  const btPerishableInput = document.getElementById("btPerishableInput");
  if (btPerishableInput) {
    btPerishableInput.addEventListener("input", (e) =>
      store.setBacktestCosts({ perishablePct: e.target.value })
    );
  }
  const btResetBtn = document.getElementById("btResetBtn");
  if (btResetBtn) {
    btResetBtn.addEventListener("click", () => store.resetBacktestCosts());
  }
}

function updateBacktestInPlace(state) {
  const container = document.getElementById("backtestResults");
  const bt = state.metrics?.horizons?.[String(state.horizon)]?.economic_backtest;
  if (!container || !bt) return;
  container.innerHTML = renderBacktestResultsHtml(
    bt,
    state.horizon,
    state.backtestDurablePct,
    state.backtestPerishablePct
  );
  const dIn = document.getElementById("btDurableInput");
  if (dIn && document.activeElement !== dIn) dIn.value = String(state.backtestDurablePct);
  const pIn = document.getElementById("btPerishableInput");
  if (pIn && document.activeElement !== pIn) pIn.value = String(state.backtestPerishablePct);
}

function updateSimulatorInPlace(state) {
  const fc = state.history?.latest_forecast;
  const ledgerEl = document.getElementById("simulatorLedger");
  if (!fc || !ledgerEl) return;
  ledgerEl.innerHTML = renderSimulatorLedgerHtml(fc, state.simQuantity);
  const simInput = document.getElementById("simQtyInput");
  if (simInput && document.activeElement !== simInput) {
    simInput.value = String(state.simQuantity);
  }
  root.querySelectorAll("button[data-qty]").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.qty) === Number(state.simQuantity));
  });
}

function render(state, reason) {
  // Targeted updates avoid rebuilding/flickering Chart.js canvases.
  if (reason === "sim" && state.activeTab === "forecast") {
    updateSimulatorInPlace(state);
    return;
  }
  if (reason === "backtest" && state.activeTab === "metrics") {
    updateBacktestInPlace(state);
    return;
  }
  if (reason === "chart" && state.activeTab === "forecast" && state.history?.latest_forecast) {
    renderPriceChart(document.getElementById("priceChart"), state.history, {
      showBand: state.showBand,
    });
    const legendStrip = root.querySelector(".chart-legend-strip");
    if (legendStrip) {
      const fc = state.history.latest_forecast;
      legendStrip.innerHTML = `
        <span class="legend-item"><span class="swatch-solid"></span>Gerçekleşen Ort.</span>
        <span class="legend-item"><span class="swatch-dashed"></span>T+${fc.horizon_days}G Tahmin</span>
        ${state.showBand ? `<span class="legend-item"><span class="swatch-band"></span>p10–p90 Bandı</span>` : ""}
      `;
    }
    return;
  }

  // Remember focus & watchlist scroll position during full renders.
  const activeElId = document.activeElement?.id;
  const activeSelStart = document.activeElement?.selectionStart;
  const wlScroll = root.querySelector(".watchlist-body")?.scrollTop ?? 0;

  destroyAllCharts();
  const mainSection =
    state.activeTab === "forecast"
      ? renderForecastWorkspace(state)
      : renderMetricsSheet(state);

  root.innerHTML = `
    ${renderMasthead(state)}
    <main class="page-frame">
      ${renderNoticeBar(state)}
      ${renderLedgerStrip(state)}
      ${mainSection}
    </main>
  `;

  if (state.activeTab === "forecast" && state.history?.latest_forecast) {
    renderPriceChart(document.getElementById("priceChart"), state.history, {
      showBand: state.showBand,
    });
    renderFactorChart(document.getElementById("factorChart"), state.factors);
  }

  wireEvents();

  const wlBody = root.querySelector(".watchlist-body");
  if (wlBody && wlScroll > 0) wlBody.scrollTop = wlScroll;

  if (activeElId === "searchInput" || activeElId === "simQtyInput") {
    const el = document.getElementById(activeElId);
    if (el) {
      el.focus();
      if (typeof activeSelStart === "number" && el.type !== "number") {
        el.setSelectionRange(activeSelStart, activeSelStart);
      }
    }
  }
}

store.subscribe(render);
store.init();
