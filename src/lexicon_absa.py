
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.base import ABSAAnalyzer, AspectSentiment


#load model, donwload if needed
def _load_spacy_model():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")

class LexiconABSA(ABSAAnalyzer):

    #vader and spacy
    def __init__(self):
        #init sentiment analizer
        self.nlp = _load_spacy_model()
        self.vader = SentimentIntensityAnalyzer()

    def analyze(self, text: str):
        doc = self.nlp(text)
        aspect_results = []

        # iterate over noun chunks to find aspects
        for chunk in doc.noun_chunks:
            aspect = chunk.text.strip()
            related_opinions = self._find_related_opinions(chunk.root)

            if not related_opinions:
                continue

            scores = []
            # calculate sentiment scores
            for token, negated in related_opinions:
                score = self.vader.polarity_scores(token.text)["compound"]
                if negated:
                    score = -score
                scores.append(score)

            if not scores:
                continue

            avg_score = sum(scores) / len(scores)
            # set sentiment label based on average score
            sentiment = (
                "positive" if avg_score >= 0.05
                else "negative" if avg_score <= -0.05
                else "neutral"
            )

            # add aspect sentiment result
            aspect_results.append(
                AspectSentiment(
                    aspect=aspect,
                    sentiment=sentiment,
                    confidence=abs(avg_score),
                    text_span=(chunk.start_char, chunk.end_char)
                )
            )

        return aspect_results

    def _find_related_opinions(self, aspect_root):

        opinions = []

        # check children of the aspect for adjectives
        for child in aspect_root.children:
            if child.pos_ == "ADJ":
                neg = any(c.dep_ == "neg" for c in child.children)
                opinions.append((child, neg))

        # check the head of the aspect for verbs
        head = aspect_root.head
        if head.pos_ in {"VERB", "ADJ"}:
            neg = any(c.dep_ == "neg" for c in head.children)
            opinions.append((head, neg))

        return opinions
