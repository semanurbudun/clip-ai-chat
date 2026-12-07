# CLIP AI Chat · Görüntülü Sohbet Uygulaması

CLIP modeliyle görsellerdeki ana nesneyi tanıyan, bu nesne için anahtar kelimeler üreten ve web'de ilgili içerikleri arayan, komut satırında çalışan bir yapay zekâ uygulaması. Sohbet bağlamını tur tur takip eder: aynı kategoride art arda gelen görseller, önceki nesneyle birlikte aranır.

> Demo videosu: `CLIP-Demo-Video.mp4` · Teknik rapor: `2_CLIP_Teknik_Rapor.pdf`

---

## Özellikler

- **Sıfır-örnekli (zero-shot) görsel sınıflandırma:** OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`) modeli ile eğitim gerektirmeden nesne tanıma.
- **Geniş kategori sözlüğü:** 16 kategori ve 409 nesne, Türkçe karşılıklarıyla birlikte (Türk mutfağı, dünya mutfağı, giyim, teknoloji, araç, hayvan, mobilya, doğa, spor, müzik vb.).
- **Düşük güven kontrolü:** Güven %50'nin altındaysa en olası 3 tahmin gösterilir ve kullanıcı birini seçebilir ya da turu atlayabilir.
- **Anahtar kelime çıkarımı:** Nesneye ve görsele özgü nitelikler CLIP ile puanlanarak seçilir.
- **Bağlamsal web araması:** DuckDuckGo (`ddgs`) ile arama yapılır, sayfa içerikleri `trafilatura` / BeautifulSoup ile okunur ve alakasız sonuçlar filtrelenir.
- **Kayıt:** Her tur `records.json` dosyasına kaydedilir (kaynak, nesne, kategori, güven, anahtar kelimeler, sorgu, sonuçlar, önceki nesneler).
- **GPU desteği:** CUDA varsa otomatik olarak kullanılır, yoksa CPU'da çalışır.

## Nasıl Çalışır?

```
Görsel (URL / dosya yolu)
        │
        ▼
 ImageAnalyzer ──► CLIP ile sınıflandırma (kategori + nesne + güven)
        │
        ▼
 KeywordExtractor ──► Nesneye özgü anahtar kelimeler
        │
        ▼
 build_query ──► Sohbet bağlamıyla arama sorgusu
        │
        ▼
 WebSearcher ──► DuckDuckGo araması + sayfa metni + alaka filtresi
        │
        ▼
 RecordManager ──► records.json
```

## Proje Yapısı

| Dosya | Açıklama |
|---|---|
| `main.py` | Uygulamanın giriş noktası; sohbet döngüsü ve sorgu oluşturma |
| `analyzer.py` | CLIP modelinin yüklenmesi, görsel okuma, sınıflandırma ve top-k tahmin |
| `categories.py` | Kategori ve nesne sözlüğü (İngilizce → Türkçe) |
| `keywords.py` | CLIP tabanlı anahtar kelime çıkarımı |
| `searcher.py` | Web araması, sayfa içeriği okuma ve alaka filtresi |
| `storage.py` | Tur kayıtlarının JSON olarak saklanması |
| `requirements.txt` | Python bağımlılıkları |
| `araba.jpg`, `canta.jpg`, `yemek.jpg` | Deneme görselleri |

## Kurulum

**Gereksinimler:** Python 3.10+ (3.11 ile geliştirildi), internet bağlantısı (ilk çalıştırmada CLIP ağırlıkları indirilir ve web araması yapılır).

```bash
git clone https://github.com/<kullanici-adi>/clip-ai-chat.git
cd clip-ai-chat

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> GPU kullanmak istiyorsanız PyTorch'u sisteminize uygun CUDA sürümüyle kurun: https://pytorch.org/get-started/locally/

## Kullanım

```bash
python main.py
```

Ardından bir görsel URL'si ya da dosya yolu girin. Çıkmak için `q` yazın.

Örnek çıktı (değerler temsilidir):

```
--- Tur 1 ---
Görüntü URL / dosya yolu (q=çıkış): yemek.jpg
⏳ Görüntü yükleniyor...
🧠 Obje tanınıyor...
✅ Obje: lahmacun (kategori: turk_mutfagi, güven: 82.40%)
   En olası 3: lahmacun [turk_mutfagi] (82.4%), pide [turk_mutfagi] (9.1%), ...
🔑 Anahtar kelimeler (5): ...
🌐 Aranıyor: '"lahmacun" ...'

📄 Sonuçlar:
--- Sonuç 1 ---
...
💾 Kayıt eklendi (records.json)
```

## Kayıt Formatı

`records.json` içindeki her kayıt şu alanları içerir:

```json
{
  "tur": 1,
  "kaynak": "yemek.jpg",
  "obje_en": "lahmacun",
  "obje_tr": "lahmacun",
  "kategori": "turk_mutfagi",
  "guven": 0.824,
  "anahtar_kelimeler": ["..."],
  "sorgu": "\"lahmacun\" ...",
  "arama_sonuclari": ["..."],
  "onceki_objeler": []
}
```

## Sınırlamalar

- Tanıma, `categories.py` içindeki nesne listesiyle sınırlıdır; listede olmayan nesneler en yakın sınıfa atanır.
- Web araması DuckDuckGo'ya bağlıdır; hız sınırı veya bağlantı sorunlarında sonuç dönmeyebilir.
- İlk çalıştırmada model ağırlıklarının indirilmesi biraz zaman alabilir.

## Geliştirici

**Semanur Büdün** · Fikirbuzz
