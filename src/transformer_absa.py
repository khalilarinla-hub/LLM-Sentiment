
from __future__ import annotations
from typing import List, Dict
import math

from .base import AspectSentiment, ABSAAnalyzer
from .utils import find_span, clamp01


class ML_ABSA(ABSAAnalyzer):
    """
    Transformer-based ABSA using a pre-trained HF model (default:
    'yangheng/deberta-v3-base-absa-v1.1').

    Notes:
    - Works fully on Python 3.12 (PyTorch supported).
    - On Python 3.13 (where torch may be unavailable), initialization will fail
      gracefully and tests will SKIP (as intended).
    """

    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1") -> None:
        self.model_name = model_name
        self.ready = False
        self._init_error = None

        # Try loading transformers + model
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline  # type: ignore
            self._hf_AutoTokenizer = AutoTokenizer
            self._hf_AutoModelForSequenceClassification = AutoModelForSequenceClassification

            # Load once; let HF handle caching
            self.tokenizer = self._hf_AutoTokenizer.from_pretrained(self.model_name)
            self.model = self._hf_AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.pipe = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                return_all_scores=True
            )
        except Exception as e:
            self._init_error = e
            # keep ready=False so tests skip
            return

        # Optional spaCy (fast noun-phrase mining); fall back to simple split if missing
        try:
            import spacy  # type: ignore
            self._nlp = spacy.load("en_core_web_sm")
            self._use_spacy = True
        except Exception:
            self._nlp = None
            self._use_spacy = False

        self.ready = True

    # ---------------- helpers ----------------
    @staticmethod
    def _normalize_label(label: str) -> str:
        l = (label or "").strip().lower()
        if l in {"positive", "negative", "neutral"}:
            return l
        if l in {"pos", "+", "good"}:
            return "positive"
        if l in {"neg", "-", "bad"}:
            return "negative"
        return "neutral"

    @staticmethod
    def _unique_in_order(items: List[str]) -> List[str]:
        seen: Dict[str, bool] = {}
        out: List[str] = []
        for x in items:
            k = x.lower().strip()
            if k and k not in seen:
                seen[k] = True
                out.append(x)
        return out

    def _aspect_terms(self, text: str) -> List[str]:
        """
        Extract candidate aspect spans.
        Prefer compound noun phrases via spaCy; otherwise fall back to unique nouns by token text,
        and ultimately 'overall' if nothing is found.
        """
        if self._use_spacy and self._nlp is not None:
            doc = self._nlp(text)
            aspects: List[str] = []

            # Prefer compound NOUN/PROPN heads with left 'compound' modifiers (e.g., "battery life")
            for tok in doc:
                if tok.pos_ in {"NOUN", "PROPN"}:
                    left_compounds = [t for t in tok.lefts if t.dep_ == "compound"]
                    phrase_tokens = left_compounds + [tok]
                    phrase = " ".join(t.text for t in phrase_tokens)
                    aspects.append(phrase)

            aspects = self._unique_in_order(aspects)
            return aspects or ["overall"]

        # Fallback: very basic noun-ish heuristics
        words = [w for w in text.split() if w.isalpha()]
        return self._unique_in_order(words) or ["overall"]

    # --------------- main API ----------------
    def analyze(self, text: str) -> List[AspectSentiment]:
        if not getattr(self, "ready", False):
            raise RuntimeError(f"Transformer model not initialized: {getattr(self, '_init_error', 'unknown error')}")

        aspects = self._aspect_terms(text)

        results: List[AspectSentiment] = []
        for aspect in aspects:
            # Many ABSA models expect the aspect in the input prompt.
            # This generic prompt works decently across classification heads:
            prompt = f"Aspect: {aspect} || Text: {text}"
            try:
                scores = self.pipe(prompt)[0]  # list of dicts: [{'label': 'POSITIVE', 'score': 0.98}, ...]
            except Exception:
                # On any inference hiccup, produce a neutral fallback for robustness
                results.append(AspectSentiment(
                    aspect=aspect,
                    sentiment="neutral",
                    confidence=0.5,
                    text_span=find_span(text, aspect)
                ))
                continue

            # Build label->score map, normalize label names
            label_scores: Dict[str, float] = {}
            for s in scores:
                norm = self._normalize_label(s.get("label", "neutral"))
                # if duplicates map to same normalized label, keep the highest
                score = float(s.get("score", 0.0))
                label_scores[norm] = max(score, label_scores.get(norm, 0.0))

            # pick best label; default neutral
            if label_scores:
                best_label = max(label_scores, key=label_scores.get)
                best_score = label_scores[best_label]
            else:
                best_label, best_score = "neutral", 0.5

            conf = clamp01(best_score)
            span = find_span(text, aspect)

            results.append(AspectSentiment(
                aspect=aspect,
                sentiment=best_label,
                confidence=conf,
                text_span=span
            ))

        return results
