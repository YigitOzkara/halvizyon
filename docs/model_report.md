# HalVizyon v2 — Çok Ufuklu Model Eğitim ve Ablasyon Raporu

**Oluşturulma Zamanı:** `2027-01-01T17:35:07Z`  
**Ufuklar:** `7 gün (gap=7)` ve `14 gün (gap=14)`  
**Seçim Ölçütü:** Walk-Forward CV `RMSE (TL)` (koşullu ortalama tahmini; L1 medyan çökmesi giderildi)  
**Servis Modeli:** **`Ensemble (+ Makro)`** = CV üzerinde optimize edilen `Ridge (+ Makro) + LightGBM_L2/Huber (+ Makro)` ağırlıklı harmanı + exact 5-faktör katkı kırılımı

---

## 1. Veri Özeti ve Temizlik Denetimi

- **Tarih Aralığı (Temiz):** `2016-01-02` – `2026-12-31` (`3,367` açık bülten günü)
- **Ham Satır:** `313,434` → **Temiz Satır:** `313,252` (koruma oranı: `%99.944`)
- **Son Gün (`2026-12-31`) Aktif Ürün:** `84` (`{'SEBZE': 54, 'MEYVE': 23, 'İTHAL': 7}`)
- **Birim Kırılımı:** `{'KG': 257256, 'ADET': 40162, 'BAĞ': 15834}`

---

## Ufuk: 7 Gün (`gap=7 gün`)

- **Ensemble Ağırlıkları:** `w_lgbm = 0.925`, `w_ridge = 0.075` (Ridge `alpha=2000.0`, LightGBM `huber_d5_leaves27`)
- **Holdout Penceresi:** `2026-08-27..2026-12-24` (`N=9,089`)

### 7g Walk-Forward CV — Genel (Tahmin Dağılımı Dahil)

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) | Min % | Max % | Std % | Sıfıra Yakın % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 44,356 | 4.393 | 11.834 | 7.303 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0% |
| Ridge | Fiyat + Mevsimsellik | 44,356 | 5.133 | 10.953 | 8.954 | 60.13 | -41.28 | 60.62 | 5.88 | 2.2% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 44,356 | 4.759 | 10.719 | 8.219 | 61.64 | -29.04 | 34.75 | 4.04 | 3.5% |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 44,356 | 4.780 | 10.717 | 8.261 | 61.48 | -29.78 | 36.53 | 4.16 | 3.5% |
| Ridge | Fiyat + Mevsimsellik + Makro | 44,356 | 5.184 | 10.967 | 9.102 | 62.29 | -40.34 | 65.84 | 6.33 | 1.9% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 44,356 | 4.797 | 10.779 | 8.306 | 63.14 | -25.10 | 33.28 | 4.40 | 3.2% |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 44,356 | 4.872 | 10.735 | 8.476 | 62.97 | -28.72 | 41.54 | 4.84 | 2.7% |

### 7g Holdout Test — Genel (Tahmin Dağılımı Dahil)

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) | Min % | Max % | Std % | Sıfıra Yakın % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 9,089 | 4.826 | 15.288 | 7.595 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0% |
| Ridge | Fiyat + Mevsimsellik | 9,089 | 5.608 | 15.335 | 8.933 | 62.60 | -35.72 | 55.54 | 4.94 | 2.3% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 9,089 | 5.259 | 15.014 | 8.352 | 63.27 | -20.16 | 28.92 | 3.39 | 7.3% |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 9,089 | 5.276 | 15.030 | 8.383 | 63.35 | -21.45 | 30.24 | 3.48 | 6.1% |
| Ridge | Fiyat + Mevsimsellik + Makro | 9,089 | 5.751 | 15.061 | 9.258 | 59.32 | -32.96 | 51.63 | 5.28 | 1.6% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 9,089 | 5.319 | 15.015 | 8.426 | 63.16 | -16.57 | 25.95 | 3.31 | 3.3% |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 9,089 | 5.404 | 15.002 | 8.582 | 61.46 | -19.19 | 30.30 | 3.74 | 3.9% |

### 7g Holdout Test — Kategori Kırılımı

#### 7g Holdout — SEBZE

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) |
|---|---|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 5,769 | 4.070 | 9.121 | 7.550 | 0.00 |
| Ridge | Fiyat + Mevsimsellik | 5,769 | 4.700 | 8.908 | 8.909 | 62.01 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 5,769 | 4.388 | 8.724 | 8.268 | 63.43 |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 5,769 | 4.402 | 8.730 | 8.301 | 63.36 |
| Ridge | Fiyat + Mevsimsellik + Makro | 5,769 | 4.852 | 9.041 | 9.201 | 58.13 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 5,769 | 4.466 | 8.819 | 8.362 | 63.43 |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 5,769 | 4.538 | 8.851 | 8.515 | 61.26 |

#### 7g Holdout — MEYVE

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) |
|---|---|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 2,613 | 7.198 | 24.761 | 9.115 | 0.00 |
| Ridge | Fiyat + Mevsimsellik | 2,613 | 8.142 | 25.043 | 10.392 | 64.37 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 2,613 | 7.755 | 24.501 | 9.928 | 62.76 |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 2,613 | 7.777 | 24.531 | 9.954 | 63.47 |
| Ridge | Fiyat + Mevsimsellik + Makro | 2,613 | 8.262 | 24.360 | 10.837 | 60.70 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 2,613 | 7.792 | 24.430 | 9.988 | 61.77 |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 2,613 | 7.885 | 24.381 | 10.146 | 60.88 |

#### 7g Holdout — İTHAL

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) |
|---|---|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 707 | 2.224 | 7.736 | 2.352 | 0.00 |
| Ridge | Fiyat + Mevsimsellik | 707 | 3.653 | 7.612 | 3.738 | 58.10 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 707 | 3.139 | 7.627 | 3.216 | 64.76 |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 707 | 3.166 | 7.620 | 3.244 | 61.90 |
| Ridge | Fiyat + Mevsimsellik + Makro | 707 | 3.805 | 7.475 | 3.881 | 73.33 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 707 | 3.142 | 7.602 | 3.175 | 71.43 |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 707 | 3.300 | 7.540 | 3.349 | 72.38 |

### 7g Yön Baz Çizgileri ve `AL` (Zam Uyarısı) Sinyali Başarısı (Holdout)

- **Gerçek Sınıf Dağılımı (`±%2.0`):** Artış `%22.95` (2,086) · Sabit `%58.75` (5,340) · Düşüş `%18.3` (1,663)
- **Yön Baz Çizgileri (Non-flat):** Her Zaman Artacak `%55.64` · Çoğunluk Sınıfı (UP) `%55.64` · **Ensemble (Fiyat + Mevsim)** Yön Doğr. `%63.35`
- **`AL` Sinyali (Aktif Model: Ensemble (Fiyat + Mevsim)):** Precision `%38.87` · Recall `%46.36` · F1 `%42.29` · TP `967` · Yanlış Alarm (FP) `1,521` · Pozitif Yön İsabeti `%38.87`

### 7g Büyük Fiyat Artışları (Ani Zam — Üst %10 Holdout)

| Model | N | Eşik (%) | Ort. Gerçek (%) | Ort. Tahmin (%) | MAE (TL) | RMSE (TL) | AL Recall (%) | Poz. Yön Recall (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline | 929 | 16.67 | 37.23 | 0.00 | 19.751 | 33.634 | 0.00 | 0.00 |
| Ensemble (Fiyat + Mevsim) | 929 | 16.67 | 37.23 | 2.87 | 18.175 | 32.270 | 59.85 | 79.22 |
| **Ensemble (+ Makro)** | 929 | 16.67 | 37.23 | 2.64 | 18.532 | 32.565 | 55.54 | 75.67 |

### 7g Tahmin Aralığı (`p10–p90`) Keskinlik ve Kalibrasyon Karşılaştırması

- **Göreli Bant Genişliği Formülü:** `ort((p90 - p10) / spot_fiyat) * 100`
- **Kalibrasyon İlkesi:** Her iki kalibrasyon yalnızca eğitim/CV içi son 120 günlük kalibrasyon diliminde (gap=h) ayarlanır; Holdout sadece nihai raporlamadır.

| Kategori | N | Global Kapsama (%) | Global Genişlik (%) | Global Pad | Kat. CQR Kapsama (%) | Kat. CQR Genişlik (%) | Kat. CQR Pad |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 9,089 | 81.00 | 26.64 | — | 81.45 | 27.15 | — |
| SEBZE | 5,769 | 81.85 | 28.07 | +0.0088 | 80.53 | 26.72 | +0.0022 |
| MEYVE | 2,613 | 76.58 | 27.01 | +0.0088 | 81.82 | 32.27 | +0.0346 |
| İTHAL | 707 | 90.38 | 13.62 | +0.0088 | 87.55 | 11.72 | -0.0008 |

### 7g 500 kg Alım Stratejisi Backtesti (Holdout — Son 120 Gün)

- **Varsayılan Fire/Depolama:** Dayanıklı `%1.5` (34 ürün) · Hassas `%5.0` (50 ürün)
- **Toplam İşlem:** `8,339` · **Erken Alım (`AL`):** `2,306` · **Gereksiz/Zararlı Erken Alım:** `1,439` (`%62.4`)

| Strateji | Toplam Maliyet (TL) | Strateji C Farkı (TL) | Strateji C Tasarruf (%) |
|---|---:|---:|---:|
| A — Her Zaman Bekle (T+7g) | 245,607,250.00 | +2,938,082.50 | +1.20% |
| B — Her Zaman Erken Al (T + Fire) | 251,548,386.25 | +8,879,218.75 | +3.53% |
| **C — HalVizyon Sinyali (AL ise Erken)** | **242,669,167.50** | 0,00 | 0,00% |

---

## Ufuk: 14 Gün (`gap=14 gün`)

- **Ensemble Ağırlıkları:** `w_lgbm = 0.525`, `w_ridge = 0.475` (Ridge `alpha=2000.0`, LightGBM `l2_d5_leaves27`)
- **Holdout Penceresi:** `2026-08-20..2026-12-17` (`N=9,054`)

### 14g Walk-Forward CV — Genel (Tahmin Dağılımı Dahil)

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) | Min % | Max % | Std % | Sıfıra Yakın % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 43,889 | 6.925 | 16.231 | 11.770 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0% |
| Ridge | Fiyat + Mevsimsellik | 43,889 | 7.340 | 13.634 | 13.257 | 62.19 | -59.69 | 80.11 | 9.69 | 1.2% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 43,889 | 7.066 | 13.559 | 12.668 | 62.40 | -59.80 | 40.80 | 7.87 | 1.8% |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 43,889 | 7.138 | 13.513 | 12.838 | 62.46 | -59.76 | 45.88 | 8.44 | 1.4% |
| Ridge | Fiyat + Mevsimsellik + Makro | 43,889 | 7.372 | 13.709 | 13.363 | 63.87 | -59.33 | 89.30 | 10.43 | 1.1% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 43,889 | 6.987 | 13.703 | 12.457 | 64.39 | -41.04 | 30.47 | 7.15 | 1.7% |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 43,889 | 7.094 | 13.498 | 12.779 | 64.48 | -47.53 | 54.89 | 8.58 | 1.4% |

### 14g Holdout Test — Genel (Tahmin Dağılımı Dahil)

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) | Min % | Max % | Std % | Sıfıra Yakın % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 9,054 | 7.858 | 20.896 | 12.026 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0% |
| Ridge | Fiyat + Mevsimsellik | 9,054 | 8.305 | 19.878 | 12.978 | 65.15 | -40.05 | 63.93 | 7.77 | 1.3% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 9,054 | 8.233 | 19.361 | 12.900 | 65.43 | -34.17 | 52.89 | 7.98 | 1.8% |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 9,054 | 8.238 | 19.497 | 12.894 | 65.85 | -36.44 | 56.06 | 7.79 | 1.6% |
| Ridge | Fiyat + Mevsimsellik + Makro | 9,054 | 8.470 | 19.347 | 13.499 | 61.61 | -36.54 | 57.66 | 8.19 | 0.9% |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 9,054 | 8.035 | 19.718 | 12.491 | 63.98 | -28.19 | 21.17 | 5.60 | 2.2% |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 9,054 | 8.176 | 19.472 | 12.848 | 63.47 | -28.38 | 34.10 | 6.63 | 1.6% |

### 14g Holdout Test — Kategori Kırılımı

#### 14g Holdout — SEBZE

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) |
|---|---|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 5,763 | 6.469 | 12.681 | 11.913 | 0.00 |
| Ridge | Fiyat + Mevsimsellik | 5,763 | 6.832 | 11.882 | 12.902 | 65.00 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 5,763 | 6.805 | 11.771 | 12.834 | 65.03 |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 5,763 | 6.790 | 11.784 | 12.815 | 65.39 |
| Ridge | Fiyat + Mevsimsellik + Makro | 5,763 | 7.042 | 12.100 | 13.367 | 61.39 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 5,763 | 6.655 | 11.784 | 12.394 | 64.40 |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 5,763 | 6.784 | 11.882 | 12.738 | 63.58 |

#### 14g Holdout — MEYVE

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) |
|---|---|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 2,589 | 11.899 | 33.701 | 14.343 | 0.00 |
| Ridge | Fiyat + Mevsimsellik | 2,589 | 12.152 | 32.196 | 14.957 | 65.62 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 2,589 | 11.967 | 31.140 | 14.866 | 65.75 |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 2,589 | 12.019 | 31.437 | 14.878 | 66.28 |
| Ridge | Fiyat + Mevsimsellik + Makro | 2,589 | 12.236 | 30.887 | 15.722 | 60.86 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 2,589 | 11.727 | 31.941 | 14.540 | 63.67 |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 2,589 | 11.871 | 31.341 | 14.948 | 62.30 |

#### 14g Holdout — İTHAL

| Model | Özellik Seti | N | MAE (TL) | RMSE (TL) | sMAPE (%) | Yön Doğr. (%) |
|---|---|---:|---:|---:|---:|---:|
| Naive Baseline | Yok (P_{t+h}=P_t) | 702 | 4.352 | 11.084 | 4.411 | 0.00 |
| Ridge | Fiyat + Mevsimsellik | 702 | 6.206 | 10.694 | 6.299 | 64.06 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik | 702 | 6.184 | 10.997 | 6.193 | 69.79 |
| Ensemble (Fiyat + Mevsim) | Makrosuz Ridge + LightGBM | 702 | 6.179 | 10.861 | 6.223 | 70.31 |
| Ridge | Fiyat + Mevsimsellik + Makro | 702 | 6.303 | 10.354 | 6.391 | 71.35 |
| LightGBM (L2/Huber) | Fiyat + Mevsimsellik + Makro | 702 | 5.747 | 10.582 | 5.727 | 59.38 |
| **Ensemble (+ Makro)** | Ridge + LightGBM harmanı | 702 | 5.971 | 10.421 | 6.007 | 70.83 |

### 14g Yön Baz Çizgileri ve `AL` (Zam Uyarısı) Sinyali Başarısı (Holdout)

- **Gerçek Sınıf Dağılımı (`±%3.0`):** Artış `%29.36` (2,658) · Sabit `%44.37` (4,017) · Düşüş `%26.28` (2,379)
- **Yön Baz Çizgileri (Non-flat):** Her Zaman Artacak `%52.69` · Çoğunluk Sınıfı (UP) `%52.69` · **Ensemble (+ Makro)** Yön Doğr. `%63.47`
- **`AL` Sinyali (Aktif Model: Ensemble (+ Makro)):** Precision `%43.84` · Recall `%50.23` · F1 `%46.82` · TP `1,335` · Yanlış Alarm (FP) `1,710` · Pozitif Yön İsabeti `%43.84`

### 14g Büyük Fiyat Artışları (Ani Zam — Üst %10 Holdout)

| Model | N | Eşik (%) | Ort. Gerçek (%) | Ort. Tahmin (%) | MAE (TL) | RMSE (TL) | AL Recall (%) | Poz. Yön Recall (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline | 930 | 28.57 | 54.61 | 0.00 | 28.947 | 47.123 | 0.00 | 0.00 |
| Ensemble (Fiyat + Mevsim) | 930 | 28.57 | 54.61 | 5.46 | 25.845 | 44.490 | 67.20 | 75.81 |
| **Ensemble (+ Makro)** | 930 | 28.57 | 54.61 | 4.56 | 26.626 | 44.357 | 58.82 | 73.87 |

### 14g Tahmin Aralığı (`p10–p90`) Keskinlik ve Kalibrasyon Karşılaştırması

- **Göreli Bant Genişliği Formülü:** `ort((p90 - p10) / spot_fiyat) * 100`
- **Kalibrasyon İlkesi:** Her iki kalibrasyon yalnızca eğitim/CV içi son 120 günlük kalibrasyon diliminde (gap=h) ayarlanır; Holdout sadece nihai raporlamadır.

| Kategori | N | Global Kapsama (%) | Global Genişlik (%) | Global Pad | Kat. CQR Kapsama (%) | Kat. CQR Genişlik (%) | Kat. CQR Pad |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 9,054 | 84.53 | 47.42 | — | 84.27 | 46.76 | — |
| SEBZE | 5,763 | 85.60 | 49.43 | +0.0458 | 84.44 | 47.27 | +0.0354 |
| MEYVE | 2,589 | 79.95 | 47.62 | +0.0458 | 81.85 | 50.75 | +0.0606 |
| İTHAL | 702 | 92.59 | 30.21 | +0.0458 | 91.88 | 27.81 | +0.0339 |

### 14g 500 kg Alım Stratejisi Backtesti (Holdout — Son 120 Gün)

- **Varsayılan Fire/Depolama:** Dayanıklı `%3.0` (34 ürün) · Hassas `%10.0` (50 ürün)
- **Toplam İşlem:** `8,304` · **Erken Alım (`AL`):** `2,778` · **Gereksiz/Zararlı Erken Alım:** `1,648` (`%59.32`)

| Strateji | Toplam Maliyet (TL) | Strateji C Farkı (TL) | Strateji C Tasarruf (%) |
|---|---:|---:|---:|
| A — Her Zaman Bekle (T+14g) | 243,400,750.00 | +3,061,635.00 | +1.26% |
| B — Her Zaman Erken Al (T + Fire) | 256,874,770.00 | +16,535,655.00 | +6.44% |
| **C — HalVizyon Sinyali (AL ise Erken)** | **240,339,115.00** | 0,00 | 0,00% |
