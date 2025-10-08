

import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.base import ABSAAnalyzer, AspectSentiment

class LexiconABSA(ABSAAnalyzer):
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.sentiment_analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str):
        doc = self.nlp(text)
        results = []

        for chunk in doc.noun_chunks:
            aspect = chunk.text
            sentiment_score = self.sentiment_analyzer.polarity_scores(aspect)
            compound = sentiment_score['compound']

            # Determine sentiment
            if compound >= 0.05:
                sentiment = "positive"
            elif compound <= -0.05:
                sentiment = "negative"
            else:
                sentiment = "neutral"

            results.append(
                AspectSentiment(
                    aspect=aspect,
                    sentiment=sentiment,
                    confidence=abs(compound),
                    text_span=(chunk.start_char, chunk.end_char)
                )
            )
        return results
