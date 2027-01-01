# HalVizyon Sistem Mimarisi

## 1. Katman Ayrımı ve Düşük Bağımlılık Prensibi

HalVizyon üç bağımsız katmandan oluşur:

```mermaid
flowchart LR
    API_EXT["İzmir Hal API + Makro Kaynaklar"] --> ING["ml/ingestion"]
    ING --> RAW["data/raw & data/macro"]
    RAW --> CLEAN["ml/cleaning & ml/features"]
    CLEAN --> TRAIN["ml/modeling & scripts/train.py"]
    TRAIN --> ART["models/model_bundle.joblib + metrics.json + data/serving_window.parquet"]
    ART --> PRED["ml/inference/predictor.py (BundlePredictor)"]
    PRED --> BE["backend/app (FastAPI /api/v1)"]
    BE --> FE_API["frontend/src/api + state + types"]
    FE_API --> FE_UI["frontend/src/ui (Değiştirilebilir MVP)"]
```

- **ML Katmanı (`ml/`):** Web çatısı (`FastAPI`, `Starlette`) veya arayüz kodu içermez. Tek başına `python -m scripts.fetch_data` ve `python -m scripts.train` ile çalıştırılabilir.
- **Backend Katmanı (`backend/`):** ML katmanının eğitim/temizlik iç yapısını bilmez; yalnızca `PredictorPort` arayüzü ve `BundlePredictor` üzerinden eğitilmiş artefaktları (`models/model_bundle.joblib`, `models/metrics.json`, `data/serving_window.parquet`) okur.
- **Frontend MVP Katmanı (`frontend/`):** Tip sözleşmesi (`types/contract.d.ts`), REST istemcisi (`api/client.js`), headless state store (`state/store.js`) ve ince sunum (`ui/`) katmanlarına ayrılmıştır.

## 2. Gelecekteki UI/UX Dönüşümüne Hazırlık

Bu ortamda `node`/`npm` kurulu olmadığından MVP arayüzü build gerektirmeyen modüler ES modülleriyle sunulmuştur. İlerleyen aşamada özel UI/UX skill'leri ve Next.js/React tabanlı profesyonel tasarım sistemi devreye alındığında:
1. `frontend/src/types/contract.d.ts` doğrudan yeni TypeScript projesine taşınabilir.
2. `docs/api_contract.md` ve canlı `/openapi.json` üzerinden otomatik istemci üretilebilir.
3. Backend (`/api/v1/*`) ve ML katmanında **sıfır değişiklik** gerekir.
