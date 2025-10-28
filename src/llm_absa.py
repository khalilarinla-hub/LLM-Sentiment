
from __future__ import annotations
from typing import List, Dict, Any, Optional
import json
import time

from .base import AspectSentiment, ABSAAnalyzer
from .utils import find_span, clamp01

ALLOWED = {"positive", "negative", "neutral"}

# Few-shot + strict JSON instructions.
# We also remind the model to always include "pairs".
PROMPT = """You are an aspect-based sentiment analyzer.
Given the INPUT text, extract (aspect, sentiment, confidence) for each distinct aspect.

Return STRICT JSON ONLY with this shape:
{{"pairs":[{{"aspect":"<string>","sentiment":"positive|negative|neutral","confidence":0.0}}]}}

Rules:
- "pairs" must be an array (possibly empty).
- Use lowercase labels: positive, negative, or neutral only.
- Confidence is a float in [0,1]. If unsure, use 0.5.
- No commentary, no code fences.

Examples:
INPUT: "The pizza was delicious but the service was terrible."
OUTPUT: {{"pairs":[{{"aspect":"pizza","sentiment":"positive","confidence":0.9}},
                  {{"aspect":"service","sentiment":"negative","confidence":0.95}}]}}

INPUT: "Battery life isn't great, but the screen is fantastic."
OUTPUT: {{"pairs":[{{"aspect":"battery life","sentiment":"negative","confidence":0.7}},
                  {{"aspect":"screen","sentiment":"positive","confidence":0.85}}]}}

Now analyze:
INPUT:
{input_text}
"""


def _normalize_label(s: str) -> str:
    s = (s or "").strip().lower()
    if s in ALLOWED:
        return s
    # very small normalization for common variants
    if s in {"pos", "positive.", "+", "good"}:
        return "positive"
    if s in {"neg", "-", "bad", "negative."}:
        return "negative"
    return "neutral"

def _coerce_pairs(obj: Any) -> List[Dict[str, Any]]:
    try:
        pairs = obj.get("pairs", [])
        if not isinstance(pairs, list):
            return []
        return pairs
    except Exception:
        return []

class LLMABSA(ABSAAnalyzer):
    """
    LLM-based ABSA using a local Ollama model.
    Ensures JSON-only output via format='json', retries on parsing failures,
    and normalizes labels + confidence.
    """

    def __init__(self, model: str = "llama3", timeout: float = 30.0, max_retries: int = 3) -> None:
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        try:
            from ollama import Client
            self.client = Client()
            self.ready = True
            self._init_error = None
        except Exception as e:
            self.ready = False
            self._init_error = e

    def _call_llm(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Ask the model for STRICT JSON. We set format='json' so Ollama enforces JSON output.
        Returns a parsed dict or None if parsing failed.
        """
        payload = {
            "model": self.model,
            "prompt": PROMPT.format(input_text=text),
            "format": "json",          # <-- JSON mode
            "options": {
                "temperature": 0.2,    # more deterministic
            }
        }
        resp = self.client.generate(**payload)

        raw = resp.get("response", "")
        try:
            return json.loads(raw)
        except Exception:
            return None

    def analyze(self, text: str) -> List[AspectSentiment]:
        if not getattr(self, "ready", False):
            raise RuntimeError(f"ollama not initialized: {getattr(self, '_init_error', 'unknown error')}")

        # retry with exponential backoff if JSON is malformed
        data = None
        delay = 0.6
        for attempt in range(self.max_retries):
            data = self._call_llm(text)
            if isinstance(data, dict) and "pairs" in data:
                break
            time.sleep(delay)
            delay *= 1.8

        if not isinstance(data, dict) or "pairs" not in data:
            # final guard: last-ditch attempt with an explicit reminder (still JSON mode)
            data = self._call_llm(text + "\nReturn STRICT JSON only.")
            if not isinstance(data, dict) or "pairs" not in data:
                raise ValueError("LLM did not return valid JSON with a 'pairs' array.")

        pairs = _coerce_pairs(data)
        results: List[AspectSentiment] = []

        for p in pairs:
            aspect = str(p.get("aspect", "overall")).strip() or "overall"
            sentiment = _normalize_label(p.get("sentiment", "neutral"))
            try:
                confidence = float(p.get("confidence", 0.5))
            except Exception:
                confidence = 0.5
            confidence = clamp01(confidence)

            span = find_span(text, aspect)
            # If not found, keep None (the dataclass permits optional span), or fallback to (0,0) if your dataclass requires a tuple
            results.append(
                AspectSentiment(
                    aspect=aspect,
                    sentiment=sentiment,
                    confidence=confidence,
                    text_span=span
                )
            )
        return results
