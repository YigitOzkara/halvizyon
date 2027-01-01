# HalVizyon — İzmir Hal Emtia Fiyat Tahmini ve Satın Alma Karar Terminali

İzmir Büyükşehir Belediyesi Hal'inin **2016–2026** dönemine ait günlük fiyatları (**84 aktif ürün**: sebze, meyve ve ithal), mevsimsellik bileşenleri, gecikmeli haftalık **USD/TRY** ve **İzmir motorin** serileri ile yayım tarihli aylık **TÜFE** verilerini birleştirerek **7 günlük (7G)** ve **14 günlük (14G)** fiyat tahmini, faktör etki kırılımı ve satın alma zamanlama desteği sunan uçtan uca makine öğrenmesi ve karar destek uygulaması.

**Canlı Demo:** [https://halvizyon.onrender.com/](https://halvizyon.onrender.com/)  
<sub>Not: Ücretsiz Render planı kullanıldığından ilk açılış (soğuk başlangıç) yaklaşık 30–50 saniye sürebilir.</sub>

---

## Arayüz Önizleme

| Tahmin Terminali (`7G` · Fiyat Seyri, Faktör Etki ve Simülatör) | Model Doğrulama (`AL` Sinyali, Ani Zam ve 500 kg Backtest) |
| :---: | :---: |
| ![HalVizyon Tahmin Terminali](docs/images/terminal.png) | ![HalVizyon Model Doğrulama ve 500 kg Backtest](docs/images/validation.png) |

---

## Öne Çıkan Özellikler

- **Zaman Sızıntısız (Leakage-Free) Log-Getiri Panel Modeli:** Ham TL seviyesi yerine ufka özgü log getiri (`y = log(P_{t+h} / P_t)`) hedeflenir; haftalık USD/TRY ve motorin `shift(1)` + `merge_asof(..., direction="backward")`, aylık TÜFE ise yayım tarihinden itibaren lineer interpolasyon yapılmadan ileri taşınır (`ffill`).
- **Kronolojik Doğrulama ve Otomatik CV Kazanan Seçimi:** `gap=h` gün ayrımlı 5 katmanlı genişleyen **Walk-Forward Çapraz Doğrulama** ve raporlama amaçlı son **120 günlük Holdout Test** kullanılır. Her ufukta servis modeli yalnızca Walk-Forward CV `RMSE (TL)` ölçütüne göre otomatik seçilir (Holdout'a bakarak model değiştirilmez).
- **Kalibre `p10–p90` Tahmin Aralığı (Kategori Bazlı Signed CQR):** `%80` hedef kapsamayı korumak ve aşırı geniş kategorileri (ör. ithal ürünler) daraltmak için eğitim/CV içi son 120 günlük kalibrasyon diliminde ayarlanan kategori bazlı conformal quantile aralıkları üretilir.
- **Açıklanabilir 5-Faktör Etki Kırılımı:** Her ürün tahmini için fiyat momentumu, mevsimsellik, USD/TRY, motorin ve TÜFE katkıları (`TreeSHAP + Ridge`) toplamsal olarak sunulur.
- **500 kg Ekonomik Alım Backtesti (Fire / Depolama Dahil):** 84 aktif ürün saklanabilirlik sınıfına göre (**34 Dayanıklı / 50 Hassas**) ayrılır; *Her Zaman Bekle*, *Her Zaman Erken Al (fire dahil)* ve *HalVizyon Sinyali* stratejileri canlı ayarlanabilir fire oranlarıyla kıyaslanır.
- **Hafif ve Bulut Uyumlu Servis:** Render ücretsiz planı (`512 MB RAM`) sınırları içinde çalışacak şekilde ince `data/serving_window.parquet` kesiti, sabitlenmiş çalışma zamanı bağımlılıkları (`~242 MB` yerel RSS, `3,13 MB` kaynak+artefakt repo boyutu) ve `render.yaml` Blueprint yapılandırmasıyla paketlenmiştir.

---

## Özet Doğrulama Bulguları (`7G` ve `14G`)

Aşağıdaki tüm sayılar doğrudan eğitilmiş [`models/metrics.json`](models/metrics.json) çıktısından alınmıştır (Holdout dönemi: son 120 gün; `N = 84` aktif ürün üzerinden 500 kg backtest).

| Metrik | **7 Günlük Ufuk (`gap=7`)** | **14 Günlük Ufuk (`gap=14`)** |
| :--- | :--- | :--- |
| **Aktif CV Kazananı** | **`Ensemble (Fiyat + Mevsim)`** (`%92,5 LGBM / %7,5 Ridge`) | **`Ensemble (+ Makro)`** (`%52,5 LGBM / %47,5 Ridge`) |
| **Walk-Forward CV RMSE (TL)** | **`10,717`** *(Naive: `11,834`)* | **`13,498`** *(Naive: `16,231`)* |
| **Holdout RMSE (TL)** | **`15,030`** *(Naive: `15,288`)* | **`19,472`** *(Naive: `20,896`)* |
| **Non-flat Yön Doğr. vs Gerçek Baz** | **`%63,35`** *(Her Zaman Artacak / Çoğunluk: `%55,64`)* | **`%63,47`** *(Her Zaman Artacak / Çoğunluk: `%52,69`)* |
| **`AL` Sinyali (Precision / Recall / F1)** | `%38,87` / `%46,36` / `%42,29` *(TP: `967`, FP: `1.521`)* | `%43,84` / `%50,23` / `%46,82` *(TP: `1.335`, FP: `1.710`)* |
| **Ani Zam (Üst `%10`) Yakalama** | AL Recall: **`%59,85`** · Poz. Yön: **`%79,22`** *(eşik `+%16,67`, RMSE `32,270` vs Naive `33,634`)* | AL Recall: **`%58,82`** · Poz. Yön: **`%73,87`** *(eşik `+%28,57`, RMSE `44,357` vs Naive `47,123`)* |
| **Signed CQR `p10–p90` Kapsama (Genişlik)** | Genel: **`%81,45`** (`%27,15`) · İthal: `%87,55` (`%11,72`) | Genel: **`%84,27`** (`%46,76`) · İthal: `%91,88` (`%27,81`) |
| **500 kg Backtest — C vs A (Bekle)** | **`+2.938.082 ₺` (`+%1,20`)** *(fire: `%1,5 / %5,0`)* | **`+3.061.635 ₺` (`+%1,26`)** *(fire: `%3,0 / %10,0`)* |
| **500 kg Backtest — C vs B (Erken Al)** | **`+8.879.219 ₺` (`+%3,53`)** *(AL: `2.306`, zararlı: `1.439`)* | **`+16.535.655 ₺` (`+%6,44`)** *(AL: `2.778`, zararlı: `1.648`)* |

> **Makro katkısı hakkında dürüst not:** `7G` ufkunda makrosuz ensemble CV RMSE'de (`10,717 TL`) makro eklenmiş ensemble'dan (`10,735 TL`) daha iyi sonuç verdiği için `7G`'de otomatik olarak **`Ensemble (Fiyat + Mevsim)`** aktiftir. `14G` ufkunda ise makro göstergeler hem CV RMSE'de (`13,498 TL` vs `13,513 TL`) hem CV yön doğruluğunda (`%64,48` vs `%62,46`) öne geçtiği için **`Ensemble (+ Makro)`** aktiftir. Göreli bant genişliği formülü: `ort((p90 − p10) / spot_fiyat) × 100`.

---

## Sistem Mimarisi

```mermaid
flowchart LR
    A["İzmir Hal API + Makro Seriler<br/>(USD/TRY · Motorin · TÜFE)"] --> B["ETL & Leakage-Free<br/>Feature Engineering"]
    B --> C["Walk-Forward CV (gap=h)<br/>Ridge · LightGBM · Signed CQR"]
    C --> D["Hafif Artefaktlar<br/>(model_bundle.joblib · metrics.json<br/>serving_window.parquet)"]
    D --> E["FastAPI REST v1<br/>(Render Web Service)"]
    E --> F["HalVizyon Emtia Terminali<br/>(Chart.js · 7G/14G · Backtest)"]
```

---

## Hızlı Başlangıç (Windows PowerShell)

```powershell
# 1. Gerçek İzmir Hal (2016–2026) ve makro serileri indir (resumable / idempotent)
python -m scripts.fetch_data

# 2. Temizlik, özellik mühendisliği, walk-forward CV, CQR kalibrasyon ve artefakt üretimi
python -m scripts.train

# 3. Otomatik doğrulama ve sözleşme testleri
pytest -v

# 4. FastAPI + HalVizyon arayüzünü yerelde başlat
python -m uvicorn backend.app.main:app --reload
```

Yerel adresler:
- **Emtia Terminali:** `http://127.0.0.1:8000/`
- **Swagger API Dokümantasyonu:** `http://127.0.0.1:8000/docs`
- **OpenAPI 3.1 Sözleşmesi:** `http://127.0.0.1:8000/openapi.json`

> **Bulut dağıtım notu:** Render ücretsiz planda `data/raw/` repoda yer almadığından tüm tahmin, analiz, faktör kırılımı, model doğrulama ve backtest uç noktaları doğrudan `models/` ve `data/serving_window.parquet` üzerinden çalışır; `POST /api/refresh` artırımlı veri indirme işlemi yerel `data/raw/` arşivine sahip ortamlarda çalıştırılır.

---

## Dokümantasyon

- [Mimari ve Katman Ayrımı](docs/architecture.md)
- [API v1 Sözleşmesi](docs/api_contract.md)
- [Makro Veri Kaynakları ve Şablonlar](docs/macro_data_spec.md)
- [Model Eğitim ve Ablasyon Raporu](docs/model_report.md)
