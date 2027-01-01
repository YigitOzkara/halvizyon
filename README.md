# HalVizyon

İzmir Büyükşehir Belediyesi Hal 2016–2026 günlük fiyatları, mevsimsellik, haftalık USD/TRY, haftalık İzmir Motorin (dizel) ve aylık TÜFE kullanarak **7 günlük fiyat tahmini** üreten düşük bağımlılıklı ML + FastAPI + modüler MVP sistemi. (Hava durumu verisi kapsam dışıdır.)

## Hızlı Başlangıç (Windows PowerShell)

```powershell
# 1. Gerçek İzmir Hal (2016-2026) ve makro verileri indir (resumable/idempotent)
python -m scripts.fetch_data

# 2. Temizlik, özellik mühendisliği, walk-forward CV, holdout ablasyon ve artefakt üretimi
python -m scripts.train

# 3. Otomatik doğrulama testleri
pytest -v

# 4. Backend API + MVP Frontend servisini başlat
uvicorn backend.app.main:app --reload
```

Servis ayağa kalktığında:
- MVP Arayüzü: `http://127.0.0.1:8000/`
- Swagger API Dokümantasyonu: `http://127.0.0.1:8000/docs`
- OpenAPI 3.1 Sözleşmesi: `http://127.0.0.1:8000/openapi.json`

## Dokümantasyon
- [Mimari ve Katman Ayrımı](docs/architecture.md)
- [API v1 Sözleşmesi](docs/api_contract.md)
- [Makro Veri Kaynakları ve Şablonlar](docs/macro_data_spec.md)
- [Model Eğitim ve Ablasyon Raporu](docs/model_report.md)
