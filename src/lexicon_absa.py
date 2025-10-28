
from __future__ import annotations
from typing import List, Tuple, Optional, Dict
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .base import AspectSentiment
from .utils import clamp01, find_span


class LexiconABSA:
    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        self.nlp = spacy.load(spacy_model)
        self.vader = SentimentIntensityAnalyzer()

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def _token_is_aspect(tok) -> bool:
        return tok.pos_ in {"NOUN", "PROPN"}

    @staticmethod
    def _token_is_opinion(tok) -> bool:
        return tok.pos_ in {"ADJ",  "VERB"}

    @staticmethod
    def _sentiment_label(score: float) -> str:
        if score > 0.05:
            return "positive"
        if score < -0.05:
            return "negative"
        return "neutral"

    # add inside class LexiconABSA (near helpers)
    def _aspect_phrase(self, head_tok):
        # include left-side 'compound' modifiers: e.g., 'battery' + 'life'
        parts = [t for t in head_tok.lefts if t.dep_ == "compound"] + [head_tok]
        start = min(t.idx for t in parts)
        end = max(t.idx + len(t.text) for t in parts)
        phrase = " ".join(t.text for t in parts)
        return phrase, (start, end)

    # ---- main ------------------------------------------------------------
    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Returns a list of AspectSentiment with ONE entry per aspect (aggregation).
        Always returns a list (never None).
        """
        results: List[AspectSentiment] = []
        if not text or not text.strip():
            return results

        doc = self.nlp(text)

        for sent in doc.sents:
            # Collect scores per aspect inside this sentence
            aspects_scores: Dict[str, List[float]] = {}
            aspects_spans: Dict[str, Tuple[int, int]] = {}

            noun_heads = [t for t in sent if self._token_is_aspect(t)]

            for token in sent:
                if not self._token_is_opinion(token):
                    continue

                # Base sentiment from the opinion token using VADER
                score = self.vader.polarity_scores(token.text)["compound"]

                # Negation flip
                # Negation: check token, its head chain, and their children
                negated = any(c.dep_ == "neg" for c in token.children) \
                          or any(any(c.dep_ == "neg" for c in anc.children) for anc in token.ancestors)
                if negated:
                    score *= -1

                # Intensifiers / diminishers via advmod
                advmods = {c.lemma_.lower() for c in token.children if c.dep_ == "advmod"}
                if advmods & {"very", "really", "extremely", "so"}:
                    score *= 1.5
                if advmods & {"slightly", "somewhat", "barely", "bit"}:
                    score *= 0.7

                # Dependency-based aspect linking
                candidate = None
                # ADJ modifying a NOUN
                if token.pos_ == "ADJ" and token.dep_ == "amod" and token.head and self._token_is_aspect(token.head):
                    candidate = token.head

                # VERB governing a NOUN
                if candidate is None and token.pos_ == "VERB":
                    objs = [c for c in token.children if c.dep_ in {"dobj", "obj"} and self._token_is_aspect(c)]
                    subs = [c for c in token.children if c.dep_ in {"nsubj", "nsubj:pass"} and self._token_is_aspect(c)]
                    candidate = (objs or subs or [None])[0]

                # Fallback: nearest noun in the sentence
                if candidate is None and noun_heads:
                    candidate = min(noun_heads, key=lambda n: abs(n.i - token.i))

                # Finalize aspect text + span
                if candidate is None:
                    aspect_text = "overall"
                    span = find_span(text, aspect_text) or (sent.start_char, sent.end_char)
                else:
                    aspect_text, span = self._aspect_phrase(candidate)

                key = aspect_text.lower()
                aspects_scores.setdefault(key, []).append(score)
                # keep first seen span for stability
                aspects_spans.setdefault(key, span)

            # Reduce per aspect into a single entry
            for key, scores in aspects_scores.items():
                avg = sum(scores) / max(1, len(scores))
                label = self._sentiment_label(avg)
                conf = clamp01(abs(avg))
                span = aspects_spans[key]
                results.append(
                    AspectSentiment(
                        aspect=text[span[0]:span[1]],
                        sentiment=label,
                        confidence=conf,
                        text_span=span,
                    )
                )

        return results
