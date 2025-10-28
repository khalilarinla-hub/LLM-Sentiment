"""

Run with:
    uvicorn src.api:app --reload

in browswr:
    http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Literal, Optional
import sys, traceback

from src.lexicon_absa import LexiconABSA
from src.transformer_absa import ML_ABSA as TransformerABSA
from src.llm_absa import LLMABSA


app = FastAPI(
    title="Aspect-Based Sentiment Analysis API",
    description="""
Unified API exposing three ABSA implementations:

Lexicon-based (spaCy + sentiment lexicon)  
Transformer-based** (Hugging Face pre-trained model)  
3*LLM-based** (local Ollama model)


""",
    version="2.0.1",
)

#response schemas
class AnalyzeRequest(BaseModel):
    text: str
    method: Literal["lexicon", "transformer", "llm"]


class AspectSentiment(BaseModel):
    aspect: str
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    start: Optional[int] = None
    end: Optional[int] = None


class AnalyzeResponse(BaseModel):
    results: List[AspectSentiment]


#initialize modes at startup
lexicon_model = LexiconABSA()
transformer_model = TransformerABSA()
llm_model = LLMABSA()

method_map = {
    "lexicon": lexicon_model,
    "transformer": transformer_model,
    "llm": llm_model,
}


#endpoints
@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Analyze text for aspect-based sentiment",
    tags=["ABSA"],
)
def analyze_text(request: AnalyzeRequest):
    """
    Analyze input text and extract pairs using the selected method.

    ### Example
    ```json
    {
      "text": "The pizza was delicious but the service was slow",
      "method": "lexicon"
    }
    ```
    """
    if request.method not in method_map:
        raise HTTPException(status_code=400, detail="Invalid method: choose lexicon, transformer, or llm")

    analyzer = method_map[request.method]

    # handle uninitialized transformer
    if hasattr(analyzer, "ready") and not getattr(analyzer, "ready", True):
        raise HTTPException(
            status_code=503,
            detail=f"{request.method} model not ready: {getattr(analyzer, '_init_error', 'unknown error')}"
        )

    try:
        results = analyzer.analyze(request.text)
        formatted: List[AspectSentiment] = []

        for r in results:

            #suppoet dataclass style outputs
            if isinstance(r, dict):
                span = r.get("text_span", (None, None))
                start, end = (span if isinstance(span, (list, tuple)) else (None, None))
                formatted.append(
                    AspectSentiment(
                        aspect=r.get("aspect"),
                        sentiment=r.get("sentiment"),
                        confidence=float(r.get("confidence", 0.0)),
                        start=start,
                        end=end,
                    )
                )
            else:
                # assume dataclass-style object
                span = getattr(r, "text_span", (None, None))
                start, end = (span if isinstance(span, (list, tuple)) else (None, None))
                formatted.append(
                    AspectSentiment(
                        aspect=getattr(r, "aspect", None),
                        sentiment=getattr(r, "sentiment", None),
                        confidence=float(getattr(r, "confidence", 0.0)),
                        start=start,
                        end=end,
                    )
                )

        return AnalyzeResponse(results=formatted)

    except Exception as e:
        # for debbug
        print("---- ERROR TRACEBACK ----", file=sys.stderr)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")


@app.get("/", tags=["Docs"])
def root():

    return {"message": "ABSA API is running. Visit /docs for Swagger UI."}
