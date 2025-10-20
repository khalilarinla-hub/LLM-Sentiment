from __future__ import annotations
from typing import Tuple, Optional
import re


#it should be a numeric value thats return value between 0.0 and 1.0
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


#find start and end and finds case-insensitive of phrase in text, return none if regex fail
def find_span(text: str, phrase: str) -> Optional[Tuple[int, int]]:
    try:
        m = re.search(re.escape(phrase), text, flags=re.IGNORECASE)
        if m:
            return (m.start(), m.end())
    except re.error:
        pass
    return None
