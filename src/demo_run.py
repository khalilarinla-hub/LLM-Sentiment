from src.lexicon_absa import LexiconABSA

text = "The pizza was delicious but the service was terrible."
analyzer = LexiconABSA()
results = analyzer.analyze(text)

for r in results:
    print(f"{r.aspect}: {r.sentiment} ({r.confidence:.2f})")
