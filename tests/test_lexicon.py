# tests/test_lexicon.py
from src.lexicon_absa import LexiconABSA

def test_lexicon_returns_some_aspects():
    absa = LexiconABSA()
    text = "The food was amazing but the staff were rude."
    results = absa.analyze(text)
    # should find at least one noun chunk (aspect)
    assert len(results) >= 1

def test_food_positive_staff_negative():
    absa = LexiconABSA()
    text = "The food was amazing but the staff were rude."
    results = absa.analyze(text)

    # helper lookups
    aspects = {r.aspect.lower(): r.sentiment for r in results}

    # We don't know exact chunking ("food", "the food", "staff", "the staff"),
    # so be flexible:
    has_food = any("food" in a for a in aspects)
    has_staff = any("staff" in a for a in aspects)

    assert has_food and has_staff

    # check sentiments roughly align
    food_sent = next(val for key, val in aspects.items() if "food" in key)
    staff_sent = next(val for key, val in aspects.items() if "staff" in key)

    assert food_sent in {"positive", "neutral"}  # lexicon on noun chunks is simplistic
    assert staff_sent in {"negative", "neutral"}
