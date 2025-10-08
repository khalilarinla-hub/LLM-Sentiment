
from src.lexicon_absa import LexiconABSA

absa = LexiconABSA()
text = "The food was amazing but the staff were rude."
results = absa.analyze(text)

for r in results:
    print(r)
