# Semanur Büdün - 2026-09-27

from analyzer import ImageAnalyzer
from keywords import KeywordExtractor
from searcher import WebSearcher
from storage import RecordManager


BANNER = r"""
=====================================================
  🖼️  GÖRÜNTÜLÜ SOHBET UYGULAMASI
-----------------------------------------------------
  - Görüntü URL'si veya dosya yolu girin
  - Çıkmak için: q
=====================================================
"""

LOW_CONFIDENCE = 0.50


def build_query(context: list, obj_tr: str, category: str, keywords: list) -> str:
    quoted_obj = f'"{obj_tr}"'
    kw_part = " ".join(keywords[:3])

    if context and context[-1]["category"] == category:
        last_obj = context[-1]["obj_tr"]
        return f'{quoted_obj} {kw_part} {last_obj}'.strip()

    return f'{quoted_obj} {kw_part}'.strip()


def main() -> None:
    print(BANNER)

    analyzer = ImageAnalyzer()

    clip_model, clip_preprocess, clip_tokenizer, device = analyzer.get_clip_components()
    extractor = KeywordExtractor(
        clip_model=clip_model,
        clip_preprocess=clip_preprocess,
        clip_tokenizer=clip_tokenizer,
        device=device,
    )
    searcher = WebSearcher(max_results=4)
    storage = RecordManager("records.json")

    context: list = []  
    turn = 1

    while True:
        print(f"\n--- Tur {turn} ---")
        src = input("Görüntü URL / dosya yolu (q=çıkış): ").strip()

        if src.lower() in ("q", "quit", "exit"):
            print("👋 Görüşürüz!")
            break
        if not src:
            print("⚠️  Boş girdi, tekrar deneyin.")
            continue

        try:
            print("⏳ Görüntü yükleniyor...")
            img = analyzer.load_image(src)

            print("🧠 Obje tanınıyor...")
            label_en, label_tr, category, score = analyzer.classify(img)

            if category == "unknown":
                print("❌ Obje tanınamadı (CLIP yüklenememiş olabilir). "
                      "Bu tur kaydedilmedi.")
                continue

            print(f"✅ Obje: {label_tr} (kategori: {category}, güven: {score:.2%})")

            top3 = analyzer.top_k(img, k=3)
            if top3:
                print("   En olası 3: " +
                      ", ".join(f"{t[2]} [{t[0]}] ({t[3]:.1%})" for t in top3))

            if score < LOW_CONFIDENCE and top3:
                print(f"⚠️  Güven düşük ({score:.1%} < {LOW_CONFIDENCE:.0%}). "
                      f"Alternatifler yukarıda.")
                choice = input(
                    "   Seçim [1-3] / Enter=mevcut tahmin / s=turu atla: "
                ).strip().lower()
                if choice == "s":
                    print("⏭️  Tur atlandı, kayıt yapılmadı.")
                    continue
                if choice in ("1", "2", "3"):
                    cat, oen, otr, sc = top3[int(choice) - 1]
                    category, label_en, label_tr, score = cat, oen, otr, sc
                    print(f"✅ Seçildi: {label_tr} (kategori: {category}, "
                          f"güven: {score:.1%})")

            keywords = extractor.extract(label_en, category, img)
            print(f"🔑 Anahtar kelimeler ({len(keywords)}): {', '.join(keywords)}")

            if context:
                print(f"💬 Sohbet bağlamı: {', '.join(c['obj_tr'] for c in context)}")

            query = build_query(context, label_tr, category, keywords)
            print(f"🌐 Aranıyor: '{query}'")
            results = searcher.search(query, obj_tr=label_tr, keywords=keywords)

            print("\n📄 Sonuçlar:")
            for i, r in enumerate(results, 1):
                print(f"\n--- Sonuç {i} ---\n{r}")

            storage.save({
                "tur": turn,
                "kaynak": src,
                "obje_en": label_en,
                "obje_tr": label_tr,
                "kategori": category,
                "guven": round(score, 4),
                "anahtar_kelimeler": keywords,
                "sorgu": query,
                "arama_sonuclari": results,
                "onceki_objeler": [c["obj_tr"] for c in context],
            })
            print(f"\n💾 Kayıt eklendi (records.json)")

            context.append({"obj_tr": label_tr, "category": category})
            turn += 1

        except ValueError as ve:
            print(f"❌ Girdi hatası: {ve}")
        except KeyboardInterrupt:
            print("\n👋 Kullanıcı çıktı.")
            break
        except Exception as e:
            print(f"❌ Beklenmeyen hata: {e}")


if __name__ == "__main__":
    main()
