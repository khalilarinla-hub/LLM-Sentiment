from src.lexicon_absa import LexiconABSA

def test_dual_direction():
    absa = LexiconABSA()
    text = "pizza was delicious but the service was terrible."
    results = absa.analyze(text)
    for r in results:
        print(r.aspect, r.sentiment, r.confidence)
