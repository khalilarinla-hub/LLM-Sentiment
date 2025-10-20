from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import ML_ABSA
from src.llm_absa import LLMABSA
from src.base import AspectSentiment

app = FastAPI(title="ABSA API", description="Unified Aspect-Based Sentiment Analysis API", version="1.0")

# init models
_lexicon = None
_transformer = None
_llm = None

class ABSARequest(BaseModel):
    text: str
    method: str  # this could be 'lexicon', 'transformer', or 'llm'

class ABSAResponse(BaseModel):
    aspect: str
    sentiment: str
    confidence: float
    start: Optional[int] = None
    end: Optional[int] = None

@app.post("/analyze", response_model=List[ABSAResponse])
def analyze(req: ABSARequest):
    global _lexicon, _transformer, _llm

    if req.method == "lexicon":
        if _lexicon is None:
            _lexicon = LexiconABSA()
        analyzer = _lexicon
    elif req.method == "transformer":
        if _transformer is None:
            _transformer = ML_ABSA()
        analyzer = _transformer
    elif req.method == "llm":
        if _llm is None:
            _llm = LLMABSA()
        analyzer = _llm
    else:
        raise ValueError("wrong method Use 'lexicon', 'transformer', or 'llm'.")

    pairs = analyzer.analyze(req.text)
    return [
        ABSAResponse(
            aspect=p.aspect,
            sentiment=p.sentiment,
            confidence=p.confidence,
            start=p.text_span[0] if p.text_span else None,
            end=p.text_span[1] if p.text_span else None
        )
        for p in pairs
    ]

@app.get("/")
def root():
    return {"message": "api is running'}"}


if __name__ == "__main__":

    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=True)
