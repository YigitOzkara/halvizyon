# HalVizyon REST API v2 Sözleşmesi

**Taban Yol:** `/api/v1` (ve top-level yenileme ucu `/api/refresh`)  
**OpenAPI Sürümü:** `3.1` (`GET /openapi.json`, Swagger UI: `GET /docs`)  
**Desteklenen Ufuklar:** `horizon=7` (7 gün, `gap=7`) ve `horizon=14` (14 gün, `gap=14`)  
**Hata Zarfı:** Tüm 4xx/5xx hatalarında standart JSON:
```json
{
  "error": {
    "code": "PRODUCT_NOT_FOUND",
    "message": "Seri bulunamadı: 999_KG"
  }
}
```

## Uç Noktalar

### `GET /api/v1/health?horizon=7|14`
Canlılık, aktif model (`Ensemble (+ Makro)`), ensemble ağırlıkları (`w_lgbm`, `w_ridge`), veri kesim tarihi, kategori dağılımı, en çok artış/düşüş beklenen ürünler ve güncel gecikmeli makro özeti (`usd_ret_4w`, `diesel_ret_4w`, `tufe_mom`, `tufe_yoy`) döner.

### `GET /api/v1/products?category=&q=&horizon=7|14&showcase=false`
Aktif ürünleri, seçili ufuk için beklenen `%` değişim ve renkli aksiyon rozeti (`AL` / `BEKLE` / `NOTR`) ile listeler. `showcase=true` verilirse yalnızca 10 vitrin ürününü döner.

### `GET /api/v1/products/{series_id}/history?days=90&horizon=7|14`
Son `days` (`1..90`) günlük gerçekleşen fiyat geçmişi (`asgari`, `ortalama`, `azami`) ve en güncel `latest_forecast` bilgisini döner.

### `GET /api/v1/forecasts?category=&horizon=7|14`
Tüm aktif ürünler için seçili ufka ait nokta tahmini + `p10–p90` tahmin aralığını döner.

### `GET /api/v1/forecasts/{series_id}?horizon=7|14`
Tek bir ürünün tahminini, sinyal rozetini (`AL`/`BEKLE`/`NOTR`) ve makro bağlamını döner.

### `GET /api/v1/forecasts/{series_id}/factors?horizon=7|14`
Her ürün tahmini için **gerçek toplanabilir etki kırılımını** (Ridge doğrusal katkı + LightGBM TreeSHAP harmanı) 5 grupta döner:
- `price_momentum` (**Fiyat Momentumu**)
- `seasonality` (**Mevsimsellik**)
- `usd` (**USD/TRY**)
- `diesel` (**Motorin**)
- `tufe` (**TÜFE**)

### `GET /api/v1/metrics`
`models/metrics.json` içeriğini döner (`horizons["7"]` ve `horizons["14"]` altında 6 modelli ablasyon tabloları, tahmin dağılımı `pred_dispersion`, `ALL / SEBZE / MEYVE / İTHAL` kırılımı ve `p10–p90` kapsama istatistikleri).

### `POST /api/refresh` (alias: `POST /api/v1/refresh`)
Artımlı olarak yeni İzmir Hal ve makro verilerini kontrol eder, temizlik boru hattını yeniden çalıştırır, `data/serving_window.parquet` servis kesitini günceller ve bellek içi tahminleyiciyi yeniler.
