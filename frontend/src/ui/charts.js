/**
 * Editorial Chart.js controller for HalVizyon.
 * Financial Times / Bloomberg visual restraint: sharp hairline grids,
 * vertical "Son Bülten" reference rule, IBM Plex Mono tabular ticks,
 * and muted semantic colors.
 */

let priceChartInstance = null;
let factorChartInstance = null;

const FONT_MONO = '"IBM Plex Mono", "Cascadia Mono", Consolas, monospace';
const FONT_SANS = '"IBM Plex Sans", -apple-system, "Segoe UI", sans-serif';

const COLOR_INK = "#141413";
const COLOR_MUTED = "#6E6A61";
const COLOR_GRID = "#E5E0D5";
const COLOR_NAVY = "#1B365D";
const COLOR_BUY = "#14532D";
const COLOR_WAIT = "#8A2C17";

function destroyPriceChart() {
  if (priceChartInstance) {
    priceChartInstance.destroy();
    priceChartInstance = null;
  }
}

function destroyFactorChart() {
  if (factorChartInstance) {
    factorChartInstance.destroy();
    factorChartInstance = null;
  }
}

export function destroyAllCharts() {
  destroyPriceChart();
  destroyFactorChart();
}

function fmtPctTR(v, digits = 2, showPlus = true) {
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

function createForecastOverlayPlugin({ cutoffIndex = -1, spotPrice = null } = {}) {
  return {
    id: "hvForecastOverlay",
    beforeDatasetsDraw(chart) {
      if (cutoffIndex < 0) return;
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      if (!xScale || !yScale) return;
      const xCutoff = xScale.getPixelForValue(cutoffIndex);
      const { ctx } = chart;
      ctx.save();

      // Subtle vertical background shading for the forecast zone
      const zoneWidth = Math.max(0, xScale.right - xCutoff);
      if (zoneWidth > 0) {
        ctx.fillStyle = "rgba(27, 54, 93, 0.045)";
        ctx.fillRect(xCutoff, yScale.top, zoneWidth, yScale.bottom - yScale.top);
      }

      // Thin low-opacity horizontal dashed reference line at current spot price
      if (spotPrice !== null && Number.isFinite(Number(spotPrice))) {
        const ySpot = yScale.getPixelForValue(Number(spotPrice));
        if (ySpot >= yScale.top && ySpot <= yScale.bottom) {
          ctx.beginPath();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = "rgba(20, 20, 19, 0.20)";
          ctx.lineWidth = 1;
          ctx.moveTo(xScale.left, ySpot);
          ctx.lineTo(xScale.right, ySpot);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      ctx.restore();
    },
    afterDatasetsDraw(chart) {
      if (cutoffIndex < 0) return;
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      if (!xScale || !yScale) return;
      const xCutoff = xScale.getPixelForValue(cutoffIndex);
      const { ctx } = chart;
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "#8C877C";
      ctx.lineWidth = 1;
      ctx.moveTo(xCutoff, yScale.top);
      ctx.lineTo(xCutoff, yScale.bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = `500 10px ${FONT_MONO}`;
      ctx.fillStyle = COLOR_MUTED;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText("Son bülten", xCutoff - 6, yScale.top + 13);
      ctx.restore();
    },
  };
}

export function renderPriceChart(canvas, history, { showBand = true } = {}) {
  if (!canvas || !window.Chart) return;
  destroyPriceChart();

  const pts = history?.points || [];
  const fc = history?.latest_forecast;
  if (!pts.length) return;

  const labels = pts.map((p) => p.date.slice(5));
  const fullDates = pts.map((p) => p.date);
  const actualData = pts.map((p) => p.ortalama_ucret);
  const forecastData = new Array(pts.length).fill(null);
  const p10Data = new Array(pts.length).fill(null);
  const p90Data = new Array(pts.length).fill(null);

  const lastIdx = pts.length - 1;
  const spotPrice = fc ? Number(pts[lastIdx].ortalama_ucret) : null;
  let targetIdx = -1;

  if (fc) {
    const projSteps = fc.horizon_days === 14 ? 9 : 5;
    const rightPadSlots = 2;

    forecastData[lastIdx] = spotPrice;
    p10Data[lastIdx] = spotPrice;
    p90Data[lastIdx] = spotPrice;

    for (let i = 1; i < projSteps; i += 1) {
      labels.push("");
      fullDates.push(null);
      actualData.push(null);
      forecastData.push(null);
      p10Data.push(null);
      p90Data.push(null);
    }

    targetIdx = labels.length;
    labels.push(`+${fc.horizon_days}g`);
    fullDates.push(fc.target_date);
    actualData.push(null);
    forecastData.push(fc.pred_price_tl);
    p10Data.push(fc.p10_price_tl);
    p90Data.push(fc.p90_price_tl);

    for (let i = 0; i < rightPadSlots; i += 1) {
      labels.push("");
      fullDates.push(null);
      actualData.push(null);
      forecastData.push(null);
      p10Data.push(null);
      p90Data.push(null);
    }
  }

  const targetRadius = (r) => labels.map((_, idx) => (idx === targetIdx ? r : 0));
  const datasets = [];

  if (showBand && fc) {
    datasets.push({
      label: "p90 Üst Sınır",
      data: p90Data,
      borderColor: "rgba(27, 54, 93, 0.38)",
      backgroundColor: "rgba(27, 54, 93, 0.11)",
      borderWidth: 1,
      borderDash: [3, 3],
      pointRadius: targetRadius(2.5),
      pointBackgroundColor: "rgba(27, 54, 93, 0.55)",
      pointHoverRadius: 4,
      fill: "+1",
      spanGaps: true,
      tension: 0,
      order: 3,
    });
    datasets.push({
      label: "p10 Alt Sınır",
      data: p10Data,
      borderColor: "rgba(27, 54, 93, 0.38)",
      backgroundColor: "rgba(27, 54, 93, 0.11)",
      borderWidth: 1,
      borderDash: [3, 3],
      pointRadius: targetRadius(2.5),
      pointBackgroundColor: "rgba(27, 54, 93, 0.55)",
      pointHoverRadius: 4,
      fill: false,
      spanGaps: true,
      tension: 0,
      order: 3,
    });
  }

  datasets.push({
    label: "Gerçekleşen Ort. (TL)",
    data: actualData,
    borderColor: COLOR_INK,
    backgroundColor: "transparent",
    borderWidth: 2,
    pointRadius: 0,
    pointHoverRadius: 4,
    pointHoverBackgroundColor: COLOR_INK,
    pointHoverBorderColor: "#FCFBF8",
    pointHoverBorderWidth: 1.5,
    fill: false,
    tension: 0.12,
    order: 2,
  });

  if (fc) {
    datasets.push({
      label: `T+${fc.horizon_days}g Tahmini (TL)`,
      data: forecastData,
      borderColor: COLOR_NAVY,
      backgroundColor: COLOR_NAVY,
      borderWidth: 2.3,
      borderDash: [6, 4],
      pointRadius: targetRadius(5),
      pointHoverRadius: 7,
      pointBackgroundColor: COLOR_NAVY,
      pointBorderColor: "#FCFBF8",
      pointBorderWidth: 2,
      fill: false,
      spanGaps: true,
      tension: 0,
      order: 1,
    });
  }

  const isNarrow = (canvas.parentElement?.clientWidth || canvas.clientWidth || 720) < 520;
  const ctx = canvas.getContext("2d");
  priceChartInstance = new window.Chart(ctx, {
    type: "line",
    data: { labels, datasets },
    plugins: [createForecastOverlayPlugin({ cutoffIndex: fc ? lastIdx : -1, spotPrice })],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 220 },
      interaction: { mode: "nearest", axis: "x", intersect: false },
      layout: { padding: { top: 8, right: 14, left: 0, bottom: 0 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: COLOR_INK,
          titleColor: "#FCFBF8",
          bodyColor: "#EDE9DF",
          titleFont: { family: FONT_MONO, size: 11, weight: "600" },
          bodyFont: { family: FONT_MONO, size: 11, weight: "400" },
          padding: 10,
          cornerRadius: 2,
          displayColors: false,
          borderColor: "#2B2A27",
          borderWidth: 1,
          filter: (item) => item.raw !== null && item.raw !== undefined,
          callbacks: {
            title(items) {
              if (!items.length) return "";
              const idx = items[0].dataIndex;
              if (idx < pts.length) return fullDates[idx];
              if (idx === targetIdx) return `${fullDates[idx]} (T+${fc.horizon_days}g Tahmin)`;
              return "";
            },
            label(item) {
              const v = item.raw;
              if (v === null || v === undefined) return null;
              return `${item.dataset.label}: ${Number(v).toLocaleString("tr-TR", {
                minimumFractionDigits: 2,
                maximumFractionDigits: 2,
              })} ₺`;
            },
            afterBody(items) {
              if (!items.length) return [];
              const idx = items[0].dataIndex;
              if (idx < pts.length) {
                const p = pts[idx];
                return [
                  `Hal bandı: ${p.asgari_ucret.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} – ${p.azami_ucret.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} ₺`,
                ];
              }
              if (fc && idx === targetIdx) {
                return [
                  `Beklenen değişim: ${fmtPctTR(fc.expected_change_pct, 2, true)}`,
                  `p10–p90 aralığı: ${fc.p10_price_tl.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} – ${fc.p90_price_tl.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} ₺`,
                ];
              }
              return [];
            },
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          border: { color: COLOR_INK, width: 1 },
          ticks: {
            autoSkip: false,
            maxRotation: 0,
            padding: 6,
            color: (ctxTick) => (fc && ctxTick.index === targetIdx ? COLOR_NAVY : COLOR_MUTED),
            font: (ctxTick) => ({
              family: FONT_MONO,
              size: isNarrow ? 10 : 10.5,
              weight: fc && ctxTick.index === targetIdx ? "600" : "400",
            }),
            callback(val, idx) {
              if (fc && idx === targetIdx) return labels[idx];
              if (idx >= pts.length) return null;
              const maxHistTicks = isNarrow ? 4 : 7;
              const step = Math.max(1, Math.ceil((pts.length - 1) / (maxHistTicks - 1)));
              if (idx === 0) return labels[idx];
              if (idx === lastIdx) return isNarrow ? null : labels[idx];
              if (idx % step === 0 && lastIdx - idx >= Math.ceil(step * 0.65)) {
                return labels[idx];
              }
              return null;
            },
          },
        },
        y: {
          position: "right",
          grid: { color: COLOR_GRID, lineWidth: 1 },
          border: { display: false },
          ticks: {
            color: COLOR_MUTED,
            font: { family: FONT_MONO, size: isNarrow ? 10 : 10.5 },
            padding: isNarrow ? 5 : 8,
            maxTicksLimit: isNarrow ? 6 : 8,
            callback: (val) => `${Number(val).toLocaleString("tr-TR", { maximumFractionDigits: 0 })}\u00A0₺`,
          },
        },
      },
    },
  });
}

export function renderFactorChart(canvas, factorData) {
  if (!canvas || !window.Chart) return;
  destroyFactorChart();

  const items = factorData?.factors || [];
  if (!items.length) return;

  const sorted = [...items].sort((a, b) => Math.abs(b.pct_impact) - Math.abs(a.pct_impact));
  const labels = sorted.map((f) => f.label);
  const values = sorted.map((f) => Number(f.pct_impact));
  const maxAbs = Math.max(1.0, ...values.map((v) => Math.abs(v))) * 1.2;

  const bgColors = values.map((v) =>
    v >= 0 ? "rgba(20, 83, 45, 0.85)" : "rgba(138, 44, 23, 0.85)"
  );

  const ctx = canvas.getContext("2d");
  factorChartInstance = new window.Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Etki (puan)",
          data: values,
          backgroundColor: bgColors,
          borderRadius: 1,
          barThickness: 18,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 220 },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: COLOR_INK,
          titleColor: "#FCFBF8",
          bodyColor: "#EDE9DF",
          titleFont: { family: FONT_SANS, size: 11, weight: "600" },
          bodyFont: { family: FONT_MONO, size: 11 },
          padding: 9,
          cornerRadius: 2,
          displayColors: false,
          callbacks: {
            label(item) {
              const v = Number(item.raw);
              return `Katkı: ${fmtPctTR(v, 3, true)} puan`;
            },
          },
        },
      },
      scales: {
        x: {
          min: -maxAbs,
          max: maxAbs,
          border: { display: false },
          grid: {
            color: (ctxTick) => (Math.abs(ctxTick.tick?.value ?? 1) < 1e-6 ? COLOR_INK : COLOR_GRID),
            lineWidth: (ctxTick) => (Math.abs(ctxTick.tick?.value ?? 1) < 1e-6 ? 1.25 : 1),
          },
          ticks: {
            color: COLOR_MUTED,
            font: { family: FONT_MONO, size: 10 },
            maxTicksLimit: 7,
            callback: (v) => {
              const n = Number(v);
              if (Math.abs(n) < 0.05) return "%0";
              return fmtPctTR(n, 1, true);
            },
          },
        },
        y: {
          border: { display: false },
          grid: { display: false },
          ticks: {
            color: COLOR_INK,
            font: { family: FONT_SANS, size: 12, weight: "600" },
            padding: 8,
          },
        },
      },
    },
  });
}
