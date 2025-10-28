import os
import types

import pytest

from src.transformer_absa import ML_ABSA
from src.base import AspectSentiment



@pytest.fixture(scope="module")
def ml():
    try:
        m = ML_ABSA()  # will attempt to load HF model
        if not getattr(m, "ready", False):
            pytest.skip(f"Transformer model unavailable: {getattr(m, '_init_error', 'unknown')}")
        return m
    except Exception as e:
        pytest.skip(f"Could not initialize ML_ABSA: {e}")

def test_ml_absa_contract(ml):
    text = "Battery life is great, but the camera is disappointing."
    pairs = ml.analyze(text)
    assert isinstance(pairs, list)
    assert all(isinstance(p, AspectSentiment) for p in pairs)
    assert all(p.sentiment in {"positive", "negative", "neutral"} for p in pairs)
    # should at least return something (overall or aspects)
    assert len(pairs) >= 1

def test_ml_absa_finds_reasonable_aspects_or_overall(ml):
    text = "Screen quality is amazing; speakers are average."
    pairs = ml.analyze(text)
    aspects = {p.aspect.lower() for p in pairs}
    # either explicit aspects or fallback to 'overall'
    assert aspects or {"overall"} & aspects
