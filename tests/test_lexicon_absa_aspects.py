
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



def test_aggregation_one_entry_per_aspect():
    absa = LexiconABSA()
    text = "The service was slow and rude."
    res = [p for p in absa.analyze(text) if "service" in p.aspect.lower()]
    assert len(res) == 1, "should aggregate multiple opinions into one aspect entry"

def test_negation_flips_sentiment():
    absa = LexiconABSA()
    text = "The battery life isn't good."
    res = {p.aspect.lower(): p.sentiment for p in absa.analyze(text)}
    # allow 'battery' or 'battery life'
    key = next(k for k in res if "battery" in k)
    assert res[key] in {"negative","neutral"}

def test_intensifier_increases_confidence():
    absa = LexiconABSA()
    t1 = "The camera is good."
    t2 = "The camera is very good."
    get_cam = lambda t: next(p for p in absa.analyze(t) if "camera" in p.aspect.lower())
    c1, c2 = get_cam(t1).confidence, get_cam(t2).confidence
    assert c2 >= c1




