from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Protocol

@dataclass
class AspectSentiment:

    aspect: str                  #aspect/feature mentioned
    sentiment: str               # 'positive' | 'negative' | 'neutral'
    confidence: float            # 0.0 .. 1.0
    text_span: Optional[Tuple[int, int]] = None  # starnd.end

class ABSAAnalyzer(Protocol):

    def analyze(self, text: str) -> List[AspectSentiment]:

        ...
