# src/lexicon_absa.py
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.base import ABSAAnalyzer, AspectSentiment

def _load_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")

class LexiconABSA(ABSAAnalyzer):
    def __init__(self):
        self.nlp = _load_spacy()
        self.sentiment_analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str):
        doc = self.nlp(text)
        results = []
        for chunk in doc.noun_chunks:
            aspect = chunk.text
            score = self.sentiment_analyzer.polarity_scores(aspect)["compound"]
            sentiment = "positive" if score >= 0.05 else "negative" if score <= -0.05 else "neutral"
            results.append(AspectSentiment(aspect, sentiment, abs(score), (chunk.start_char, chunk.end_char)))
        return results
