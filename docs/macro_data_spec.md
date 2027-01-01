# Makro Veri Kaynakları, Hizalama ve CSV Şablonları

Bu projede **hiçbir sentetik/uydurma makro veri üretilmez**. Tüm seriler doğrulanmış gerçek kaynaklardan indirilmiş veya kullanıcı tarafından verilebilecek CSV override şablonlarıyla desteklenmiştir.

## 1. İndirilen Gerçek Kaynaklar

| Seri | Dosya | Kaynak | Sıklık / Dönem | Not |
|---|---|---|---|---|
| **USD/TRY** | `data/macro/usdtry_daily.csv` | Yahoo Finance (`TRY=X`) | Günlük, `2015-01-01` – `2026-12-31` | Tek günlük uç kur glitch'leri temizlenir |
| **Motorin (İzmir)** | `data/macro/diesel_izmir_daily.csv` | Opet Resmi Fiyat Arşiv API (`İzmir / Buca`, `DistrictCode=035026`, `A121`) | Fiyat değişim olayları → günlük `ffill`, `2015-01-01` – `2026-12-31` | Pompa fiyatı bir sonraki değişime kadar yasal olarak geçerlidir |
| **TÜFE (Türkiye)** | `data/macro/tufe_monthly.csv` | Eurostat API / TÜİK HICP (`prc_hicp_midx` `I15` 2014–2025 + `teicp000` `I25` 2026-01..2026-11) | Aylık, `2014-01` – `2026-11` | `2025-12` ortak ayında zincirleme bağlanmıştır. `2026-12` TÜFE 4 Ocak 2027'de açıklanacağından Aralık 2026 günleri `2026-11` değerini taşır |

## 2. Sızıntısız (Zero-Leakage) Hizalama Kuralları

- **Haftalık USD/TRY & Motorin (`data/macro/usdtry_weekly.csv`, `diesel_weekly.csv`):**
  1. Pazartesi çapalı haftalık seriye (`resample("W-MON", label="left", closed="left").last()`) özetlenir.
  2. Değişim oranları hesaplanır: `usd_ret_1w`, `usd_ret_4w`, `usd_ret_12w`, `usd_vol_4w`, `diesel_ret_1w`, `diesel_ret_4w`, `diesel_ret_12w`.
  3. Tüm özellik kolonları **`.shift(1)`** ile bir hafta ileri kaydırılır (yalnızca tamamlanmış önceki hafta görünür).
  4. Günlük hal verisine `pandas.merge_asof(..., direction="backward")` ile bağlanır.
- **Aylık TÜFE:**
  - `release_date` (takip eden ayın 3. günü; hafta sonuna gelirse ilk iş günü) tarihinden itibaren **lineer interpolasyon olmadan** `merge_asof(..., direction="backward")` ile ileri doldurulur (`ffill`).

## 3. Kullanıcı CSV Override Şablonları (`data/macro/templates/`)

Farklı bir kaynak (ör. TCMB EVDS, EPDK, Petrol Ofisi) kullanmak isterseniz aşağıdaki şablonları doldurup `python -m scripts.fetch_data --diesel-csv ... --tufe-csv ...` parametresiyle çalıştırabilirsiniz:

- `data/macro/templates/diesel_template.csv`:
  ```csv
  date,diesel_tl_per_liter
  2024-01-01,37.85
  ```
- `data/macro/templates/tufe_template.csv`:
  ```csv
  period,release_date,cpi_index,tufe_mom,tufe_yoy
  2024-01,2024-02-05,1984.02,0.0670,0.6486
  ```
  *(Not: `tufe_mom` ve `tufe_yoy` yüzde puan değil ondalık oran olarak girilir; ör. `%4,84` → `0.0484`.)*
