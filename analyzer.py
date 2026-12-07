# Semanur Büdün - 28.09.2026

from io import BytesIO
from typing import List, Tuple

import requests
import torch
from PIL import Image

try:
    import open_clip
    _CLIP_AVAILABLE = True
except ImportError:
    _CLIP_AVAILABLE = False

from categories import CATEGORIES, get_object_tr, total_objects


class ImageAnalyzer:

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._category_features = None
        self._object_features_cache = {}
        self._category_names = None

        self._load_clip()

    def get_clip_components(self):

        return self._clip_model, self._clip_preprocess, self._clip_tokenizer, self.device

    def _load_clip(self) -> None:
        if not _CLIP_AVAILABLE:
            print("[Uyarı] open_clip bulunamadı.")
            return
        try:
            print("[Bilgi] CLIP yükleniyor...")
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k"
            )
            self._clip_model = model.to(self.device).eval()
            self._clip_preprocess = preprocess
            self._clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

            print(f"[Bilgi] {len(CATEGORIES)} kategori, "
                  f"{total_objects()} obje için cache hazırlanıyor...")
            self._prepare_caches()
            print("[Bilgi] Cache hazır.")
        except Exception as e:
            print(f"[Uyarı] CLIP yüklenemedi: {e}")

    def _prepare_caches(self) -> None:
        self._category_names = list(CATEGORIES.keys())

        cat_prompts = [
            f"a photo of {CATEGORIES[c]['description']}"
            for c in self._category_names
        ]
        cat_tokens = self._clip_tokenizer(cat_prompts).to(self.device)
        with torch.no_grad():
            feats = self._clip_model.encode_text(cat_tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        self._category_features = feats

        # Her kategori için obje vektörleri
        for cat in self._category_names:
            objs = list(CATEGORIES[cat]["objects"].keys())
            prompts = [f"a photo of a {o}" for o in objs]
            tokens = self._clip_tokenizer(prompts).to(self.device)
            with torch.no_grad():
                feats = self._clip_model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            self._object_features_cache[cat] = feats

    @staticmethod
    def load_image(source: str) -> Image.Image:
        source = source.strip()
        if source.startswith(("http://", "https://")):
            try:
                resp = requests.get(source, timeout=15,
                                    headers={"User-Agent": "Mozilla/5.0"})
                resp.raise_for_status()
                return Image.open(BytesIO(resp.content)).convert("RGB")
            except Exception as e:
                raise ValueError(f"URL hatası: {e}")
        try:
            return Image.open(source).convert("RGB")
        except Exception as e:
            raise ValueError(f"Dosya hatası: {e}")

    def _encode_image(self, img: Image.Image) -> torch.Tensor:
        tensor = self._clip_preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self._clip_model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat

    def classify(self, img: Image.Image) -> Tuple[str, str, str, float]:
        """Dönüş: (obje_en, obje_tr, kategori, güven)."""
        if self._clip_model is None:
            return ("unknown", "bilinmeyen", "unknown", 0.0)

        img_feat = self._encode_image(img)

        cat_probs = (100.0 * img_feat @ self._category_features.T).softmax(dim=-1)[0]
        cat_idx = int(cat_probs.argmax().item())
        category = self._category_names[cat_idx]
        cat_conf = float(cat_probs[cat_idx].item())

        obj_feats = self._object_features_cache[category]
        obj_probs = (100.0 * img_feat @ obj_feats.T).softmax(dim=-1)[0]
        obj_idx = int(obj_probs.argmax().item())
        obj_list = list(CATEGORIES[category]["objects"].keys())
        obj_en = obj_list[obj_idx]
        obj_conf = float(obj_probs[obj_idx].item())

        obj_tr = get_object_tr(category, obj_en)
        total_conf = cat_conf * obj_conf
        return obj_en, obj_tr, category, total_conf

    def top_k(self, img: Image.Image, k: int = 5) -> List[Tuple[str, str, str, float]]:
        """Tüm kategoriler arasında en olası k tahmin."""
        if self._clip_model is None:
            return []
        img_feat = self._encode_image(img)
        cat_probs = (100.0 * img_feat @ self._category_features.T).softmax(dim=-1)[0]

        all_scores = []
        for cat_idx, cat in enumerate(self._category_names):
            obj_feats = self._object_features_cache[cat]
            obj_probs = (100.0 * img_feat @ obj_feats.T).softmax(dim=-1)[0]
            obj_list = list(CATEGORIES[cat]["objects"].keys())
            for obj_idx, obj_en in enumerate(obj_list):
                score = float(cat_probs[cat_idx] * obj_probs[obj_idx])
                all_scores.append((cat, obj_en, get_object_tr(cat, obj_en), score))

        all_scores.sort(key=lambda x: x[3], reverse=True)
        return all_scores[:k]