
from typing import List, Tuple

class AspectSentiment:
    def __init__(self, aspect: str, sentiment: str, confidence: float = 1.0, text_span: Tuple[int, int] = None):
        self.aspect = aspect
        self.sentiment = sentiment
        self.confidence = confidence
        self.text_span = text_span

    def __repr__(self):
        return f"<AspectSentiment(aspect='{self.aspect}', sentiment='{self.sentiment}', confidence={self.confidence})>"

class ABSAAnalyzer:
    def analyze(self, text: str) -> List[AspectSentiment]:
        raise NotImplementedError("Each ABSA implementation must implement this method.")
