from __future__ import annotations
from typing import List, Tuple
from dataclasses import dataclass
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .base import AspectSentiment, ABSAAnalyzer
from .utils import clamp01, find_span

class LexiconABSA:

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        self.nlp = spacy.load(spacy_model)
        self.vader = SentimentIntensityAnalyzer()

    def _token_is_opinion(self, token) -> bool:
        # adjectives/adverbs/verbs frequently carry sentiment
        return token.pos_ in {"ADJ", "ADV", "VERB"}

    def _token_is_aspect(self, token) -> bool:
        return token.pos_ in {"NOUN", "PROPN"}

    def _sentiment_label(self, score: float) -> str:
        if score > 0.05: return "positive"
        if score < -0.05: return "negative"
        return "neutral"

    def analyze(self, text: str) -> List[AspectSentiment]:
        doc = self.nlp(text)
        results: List[AspectSentiment] = []

        for sent in doc.sents:
            # collect candidate aspects in the sentence
            noun_heads = [t for t in sent if self._token_is_aspect(t)]

            for token in sent:
                if not self._token_is_opinion(token):
                    continue

                # base sentiment from VADER on the word and small window
                window = sent.text[max(token.i - 2 - sent.start, 0): token.i - sent.start + 3]
                score = self.vader.polarity_scores(token.text)["compound"]

                # negation handling
                has_neg = any(child.dep_ == "neg" for child in token.children)
                if has_neg:
                    score *= -1


                # heuristic, noun by distance
                candidate = token.head if self._token_is_aspect(token.head) else None
                if candidate is None and noun_heads:
                    candidate = min(noun_heads, key=lambda n: abs(n.i - token.i))

                if candidate is None:
                    # generic aspect
                    aspect_text = "overall"
                    span = find_span(text, aspect_text)
                else:
                    aspect_text = candidate.text
                    span = (candidate.idx, candidate.idx + len(candidate.text))

                label = self._sentiment_label(score)
                conf = clamp01(abs(score))  # map  to confidence

                results.append(AspectSentiment(
                    aspect=aspect_text,
                    sentiment=label,
                    confidence=conf,
                    text_span=span
                ))

        return results
