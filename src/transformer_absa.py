from __future__ import annotations
from typing import List
from dataclasses import dataclass

from .base import AspectSentiment, ABSAAnalyzer
from .utils import find_span, clamp01


class ML_ABSA:
    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1") -> None:
        self.model_name = model_name
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.pipe = pipeline("text-classification", model=self.model, tokenizer=self.tokenizer, return_all_scores=True)
            self.ready = True
        except Exception as e:
            #if model not available ->  leave
            self.ready = False
            self._init_error = e

    def analyze(self, text: str) -> List[AspectSentiment]:
        if not getattr(self, "ready", False):
            raise RuntimeError(f"Transformer model not initialized: {getattr(self, '_init_error', 'unknown error')}")


        # coarse sentiment per noun as a scaffold.
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text)
        aspects = [t.text for t in doc if t.pos_ in {"NOUN", "PROPN"}]
        aspects = aspects or ["overall"]

        results: List[AspectSentiment] = []
        for a in aspects:
            prompt = f"Aspect: {a}. Text: {text}"
            scores = self.pipe(prompt)[0]
            # labels like POSITIVE/NEGATIVE/NEUTRAL or similar
            label_scores = {s['label'].lower(): s['score'] for s in scores}
            # normalize common variations
            mapping = {
                'positive': 'positive', 'pos': 'positive',
                'negative': 'negative', 'neg': 'negative',
                'neutral': 'neutral',  'neu': 'neutral'
            }
            best_label = max(label_scores, key=label_scores.get)
            label = mapping.get(best_label, 'neutral')
            conf = clamp01(label_scores.get(best_label, 0.5))
            span = find_span(text, a)

            results.append(AspectSentiment(aspect=a, sentiment=label, confidence=conf, text_span=span))
        return results
