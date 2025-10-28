from __future__ import annotations
from typing import List
import json
from dataclasses import dataclass

from .base import AspectSentiment, ABSAAnalyzer
from .utils import find_span, clamp01


#template sent to LLM, where model is istructed to retun JSON
# with pairs array containing objects with aspect,sentiment and confidance
PROMPT = """You are an aspect-based sentiment analyzer.
Given the INPUT text, extract (aspect, sentiment) pairs.
Return STRICT JSON: {{"pairs":[{{"aspect": "...","sentiment":"positive|negative|neutral","confidence":0.0}}]}}.
Avoid any extra commentary.

INPUT:
{input_text}
"""

class LLMABSA:
    def __init__(self, model: str = "llama3") -> None:
        self.model = model
        # this require a local Ollama
        try:
            from ollama import Client
            self.client = Client()
            self.ready = True
        except Exception as e:
            self.ready = False
            self._init_error = e

    #send promt to LLM and return raw response string
    def _call_llm(self, text: str) -> str:

        #use stored model name and shared promnt template
        resp = self.client.generate(model=self.model, prompt=PROMPT.format(input_text=text))
        return resp.get("response", "")

    def analyze(self, text: str) -> List[AspectSentiment]:
        if not getattr(self, "ready", False):
            raise RuntimeError(f"ollama not initialized: {getattr(self, '_init_error', 'unknown error')}")

        raw = self._call_llm(text)
        #  find JSON string
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            #if no valid JSOn send clearer instruction
            raw = self._call_llm(text + "Return ONLY JSON as specified.")
            start = raw.find("{"); end = raw.rfind("}")
            if start == -1 or end == -1 or end <= start:
                #send model promt issue
                raise ValueError(f"ERROR: {raw[:200]}...")


        #parse  the extracted JSON string
        data = json.loads(raw[start:end+1])
        pairs = data.get("pairs", [])
        results: List[AspectSentiment] = []

        #convert each pair into AspectSentiment
        for p in pairs:
            #default to "overall" ascpent and netrual sentiment when fields are missing
            a = p.get("aspect", "overall")
            s = p.get("sentiment", "neutral").lower()
            #ensure that confidence is a float in 0,1
            c = clamp01(float(p.get("confidence", 0.5)))
            #find the span of aspect text within the orginal input
            span = find_span(text, a)
            results.append(AspectSentiment(aspect=a, sentiment=s, confidence=c, text_span=span))
        return results
