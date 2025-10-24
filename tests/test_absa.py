import pytest
from src.lexicon_absa import LexiconABSA
from src.base import AspectSentiment

def test_lexicon_basic():
    analyzer = LexiconABSA()
    text = "The pizza was delicious but the service was terrible."
    pairs = analyzer.analyze(text)
    assert isinstance(pairs, list)
    assert all(isinstance(p, AspectSentiment) for p in pairs)
    #  one ascpect should be found
    assert any(p.aspect.lower() in {"pizza", "service"} for p in pairs)
    #  allowed set
    assert all(p.sentiment in {"positive","negative","neutral"} for p in pairs)
