import pytest
from src.llm_absa import LLMABSA
from src.base import AspectSentiment

@pytest.fixture(scope="module")
def llm():
    """
    Fixture to initialize the LLMABSA model.
    Skips all tests if Ollama or the specified model isn't available.
    """
    try:
        model = LLMABSA()
        if not getattr(model, "ready", False):
            pytest.skip(f"Ollama not available: {getattr(model, '_init_error', 'unknown')}")
        return model
    except Exception as e:
        pytest.skip(f"LLMABSA initialization failed: {e}")

def test_llm_absa_contract(llm):
    """Ensure the LLMABSA returns AspectSentiment objects in a list."""
    text = "The battery lasts long but the screen quality is poor."
    pairs = llm.analyze(text)
    assert isinstance(pairs, list)
    assert all(isinstance(p, AspectSentiment) for p in pairs)
    assert all(p.sentiment in {"positive", "negative", "neutral"} for p in pairs)

def test_llm_absa_confidence_range(llm):
    """Ensure all confidence values are within [0, 1]."""
    text = "The camera is fantastic but charging is slow."
    pairs = llm.analyze(text)
    for p in pairs:
        assert 0.0 <= p.confidence <= 1.0

def test_llm_absa_has_aspect_field(llm):
    """Each AspectSentiment must contain an aspect text (non-empty)."""
    text = "The sound quality is amazing."
    pairs = llm.analyze(text)
    for p in pairs:
        assert isinstance(p.aspect, str)
        assert len(p.aspect.strip()) > 0

def test_llm_absa_json_handling(llm):
    """
    Ensure analyze() handles valid JSON responses gracefully.
    This test is skipped if the environment doesn't have Ollama.
    """
    text = "Keyboard feels smooth and build quality is excellent."
    result = llm.analyze(text)
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, AspectSentiment)
