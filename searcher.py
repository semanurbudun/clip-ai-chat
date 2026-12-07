# Semanur Büdün - 2026-09-27


import re
from typing import List, Optional, Set

import requests
from bs4 import BeautifulSoup

try:
    import trafilatura
    _TRAFILATURA_AVAILABLE = True
except ImportError:
    _TRAFILATURA_AVAILABLE = False

try:
    from ddgs import DDGS
    _DDG_AVAILABLE = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        _DDG_AVAILABLE = True
    except ImportError:
        _DDG_AVAILABLE = False


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}

_FACET_DUMP_REPETITION_THRESHOLD = 0.25


class WebSearcher:
    def __init__(self, max_results: int = 4) -> None:
        self.max_results = max_results

    def search(self, query: str, obj_tr: str = "", keywords: Optional[List[str]] = None) -> List[str]:
        if not _DDG_AVAILABLE:
            return ["[Uyarı] ddgs kurulu değil. 'pip install ddgs' çalıştırın."]
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=self.max_results + 2))
        except Exception as e:
            return [f"[Arama hatası] {e}"]

        relevance_terms = self._build_relevance_terms(obj_tr, keywords or [])

        snippets: List[str] = []
        for r in results:
            if len(snippets) >= self.max_results:
                break
            url = r.get("href")
            if not url:
                continue
            text = self._fetch_page_text(url)
            if not text:
                continue
            if self._looks_like_facet_dump(text):
                continue 
            if relevance_terms and not self._is_relevant(text, relevance_terms):
                continue
            snippets.append(f"🔗 {url}\n{text}")

        if not snippets:

            for r in results[: self.max_results]:
                url = r.get("href")
                if not url:
                    continue
                text = self._fetch_page_text(url)
                if text and not self._looks_like_facet_dump(text):
                    snippets.append(f"🔗 {url}\n{text}")

        return snippets or ["[Bilgi] Bu sorgu için içerik bulunamadı."]

    def _fetch_page_text(self, url: str, max_chars: int = 900) -> str:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            resp.raise_for_status()
            html = resp.text

            extracted = None
            if _TRAFILATURA_AVAILABLE:
                try:
                    extracted = trafilatura.extract(
                        html, include_comments=False, include_tables=False,
                        favor_precision=True
                    )
                except Exception:
                    extracted = None

            if extracted and len(extracted.strip()) >= 80:
                text = " ".join(extracted.split())
            else:
                soup = BeautifulSoup(html, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    tag.decompose()
                paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
                text = " ".join(p for p in paragraphs if len(p) > 40)
                if not text:
                    text = soup.get_text(" ", strip=True)

            return text[:max_chars] + ("..." if len(text) > max_chars else "")
        except Exception:
            return ""

    @staticmethod
    def _build_relevance_terms(obj_tr: str, keywords: List[str]) -> Set[str]:
        terms: Set[str] = set()
        for phrase in [obj_tr] + list(keywords):
            for word in str(phrase).lower().split():
                if len(word) > 3:
                    terms.add(word)
        return terms

    @staticmethod
    def _is_relevant(text: str, relevance_terms: Set[str]) -> bool:
        text_lower = text.lower()
        return any(term in text_lower for term in relevance_terms)

    @staticmethod
    def _looks_like_facet_dump(text: str) -> bool:

        words = text.split()
        n = len(words)
        if n < 20:
            return False

        repeated = 0
        i = 0
        while i < n:
            matched = False
            for size in (4, 3, 2):
                if i + 2 * size <= n and words[i:i + size] == words[i + size:i + 2 * size]:
                    repeated += size
                    i += size
                    matched = True
                    break
            if not matched:
                i += 1

        return (repeated / n) > _FACET_DUMP_REPETITION_THRESHOLD
