# Semanur Büdün - 2026-09-27

from typing import List, Optional

import torch
from PIL import Image

try:
    import open_clip
    _CLIP_AVAILABLE = True
except ImportError:
    _CLIP_AVAILABLE = False


CATEGORY_KEYWORDS = {
    "turk_mutfagi": ["türk mutfağı", "geleneksel", "anadolu", "lezzet", "gurme", "tarif"],
    "italyan_mutfagi": ["italyan mutfağı", "akdeniz", "makarna", "peynir", "gurme", "tarif"],
    "dunya_mutfagi": ["dünya mutfağı", "lezzet", "gurme", "restoran", "yemek", "tarif"],
    "giyim": ["moda", "giyim", "stil", "kombin", "trend", "konforlu"],
    "teknoloji": ["teknoloji", "elektronik", "inovasyon", "dijital", "akıllı", "inceleme"],
    "arac": ["ulaşım", "otomotiv", "araç", "mobilite", "sürüş", "fiyat"],
    "hayvan": ["hayvan", "doğa", "evcil", "vahşi yaşam", "sevimli", "bakım"],
    "mobilya": ["mobilya", "dekorasyon", "ev", "iç mekan", "tasarım", "konforlu"],
    "aksesuar": ["aksesuar", "moda", "stil", "tamamlayıcı", "kişisel", "hediye"],
    "doga": ["doğa", "manzara", "çevre", "peyzaj", "açık hava", "gezi"],
    "spor": ["spor", "fitness", "egzersiz", "sağlık", "aktif yaşam", "antrenman"],
    "muzik": ["müzik", "enstrüman", "ses", "sanat", "eğitim", "çalım"],
    "ofis": ["ofis", "kırtasiye", "iş", "eğitim", "organizasyon", "verimlilik"],
    "mutfak": ["mutfak", "yemek", "pişirme", "gereç", "ev", "tarif"],
    "yapi": ["mimari", "yapı", "inşaat", "şehir", "tarihi", "gezi"],
    "sanat": ["sanat", "yaratıcılık", "estetik", "kültür", "tasarım", "koleksiyon"],
}

TRAITS = {
    "fashion": "moda",
    "style": "stil",
    "trend": "trend",
    "luxury": "lüks",
    "classic": "klasik",
    "vintage": "vintage tasarım",
    "modern": "modern",
    "design": "tasarım",
    "handmade": "el yapımı",
    "decoration": "dekorasyon",
    "travel": "seyahat",
    "school": "okul",
    "office": "ofis",
    "outdoor": "açık hava",
    "sport": "spor",
    "fitness": "fitness",
    "ergonomic": "ergonomik",
    "comfortable": "konforlu",
    "technology": "teknoloji",
    "smart": "akıllı",
    "digital": "dijital",
    "music": "müzik",
    "art": "sanat",
    "game": "oyun",
    "kids": "çocuk",
    "hobby": "hobi",
    "pet": "evcil hayvan",
    "wildlife": "vahşi yaşam",
    "nature": "doğa",
    "recipe": "tarif",
    "traditional": "geleneksel",
    "delicious": "lezzetli",
    "healthy": "sağlıklı",
    "price": "fiyat",
    "gift": "hediye",
    "history": "tarihçe",
    "how to choose": "nasıl seçilir",
}

GENERAL_CANDIDATES = [
    "moda", "teknoloji", "spor", "yemek", "seyahat", "sağlık",
    "eğlence", "sanat", "doğa", "ev", "ofis", "çocuk",
    "aksesuar", "dekorasyon", "müzik", "oyun", "eğitim",
]


class KeywordExtractor:
    """Kategori bilgisi + objeye özel CLIP trait seçimi ile anahtar kelime üretir."""

    def __init__(
        self,
        clip_model=None,
        clip_preprocess=None,
        clip_tokenizer=None,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._clip_model = clip_model
        self._clip_preprocess = clip_preprocess
        self._clip_tokenizer = clip_tokenizer
        self._trait_cache = {}
        self._trait_list = list(TRAITS.keys())

    def _ensure_clip(self) -> bool:
        if self._clip_model is not None:
            return True
        if not _CLIP_AVAILABLE:
            return False
        try:
            print("[Bilgi] KeywordExtractor kendi CLIP örneğini yüklüyor "
                  "(paylaşılan model verilmedi)...")
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k"
            )
            self._clip_model = model.to(self.device).eval()
            self._clip_preprocess = preprocess
            self._clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
            return True
        except Exception:
            return False

    def extract(self, obj_en: str, category: str,
                img: Optional[Image.Image] = None,
                top_n: int = 8) -> List[str]:
        keywords: List[str] = []
        cat_kws = CATEGORY_KEYWORDS.get(category, [])

        for kw in cat_kws[:3]:
            keywords.append(kw)

        if (img is not None and obj_en and obj_en != "unknown"
                and self._ensure_clip()):
            for tr in self._clip_traits(obj_en, img, top_n=top_n):
                if tr not in keywords:
                    keywords.append(tr)

        if len(keywords) < top_n:
            for kw in cat_kws:
                if kw not in keywords:
                    keywords.append(kw)
        if len(keywords) < top_n:
            for kw in GENERAL_CANDIDATES:
                if len(keywords) >= top_n:
                    break
                if kw not in keywords:
                    keywords.append(kw)

        return keywords[:top_n]

    def _clip_traits(self, obj_en: str, img: Image.Image, top_n: int) -> List[str]:
        """Obje adıyla birleştirilmiş trait promptlarını görüntüyle eşleştirir."""
        if obj_en not in self._trait_cache:
            prompts = [
                f"a photo of a {obj_en} related to {t}" for t in self._trait_list
            ]
            tokens = self._clip_tokenizer(prompts).to(self.device)
            with torch.no_grad():
                feats = self._clip_model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            self._trait_cache[obj_en] = feats

        tensor = self._clip_preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            img_feat = self._clip_model.encode_image(tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            probs = (100.0 * img_feat @ self._trait_cache[obj_en].T).softmax(dim=-1)[0]

        top = torch.topk(probs, min(top_n, len(self._trait_list)))
        return [TRAITS[self._trait_list[int(i)]] for i in top.indices]
