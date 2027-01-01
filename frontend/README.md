# HalVizyon Frontend MVP

Bu klasör bilinçli olarak **sade, modüler ve framework'ten bağımsız** bir MVP olarak tasarlanmıştır. Node.js/npm kurulu olmasa dahi `uvicorn backend.app.main:app` tarafından doğrudan `/` altında sunulur.

## Katman Ayrımı (UI/UX Yeniden Tasarımına Hazırlık)
- `src/types/contract.d.ts`: Backend API v1 şemalarının (`docs/api_contract.md`) birebir TypeScript karşılığı.
- `src/api/client.js`: Yalnızca HTTP/REST sözleşmesini bilen saf API istemcisi (sıfır DOM bağımlılığı).
- `src/state/store.js`: Filtreleme, ürün seçimi, 90 günlük geçmiş ve metrik durumunu yöneten headless state katmanı.
- `src/ui/`: İnce sunum (DOM) bağlayıcısı ve minimal CSS.

İlerleyen aşamada Next.js / React veya özel UI/UX tasarım araçlarıyla arayüz sıfırdan yenilendiğinde yalnızca `src/ui/` katmanı değiştirilecek; API istemcisi, tip sözleşmeleri ve backend uçları değişmeden kullanılabilecektir.
