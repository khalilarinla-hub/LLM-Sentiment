import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.base import ABSAAnalyzer, AspectSentiment
import spacy


def _load_spacy_model():
   #load spacy
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


class TransformerABSA(ABSAAnalyzer):


    def __init__(self, model_name="yangheng/deberta-v3-base-absa-v1.1", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.nlp = _load_spacy_model()

    def analyze(self, text: str):
        doc = self.nlp(text)
        aspects = [chunk.text.strip() for chunk in doc.noun_chunks]
        results = []

        if not aspects:
            return []

        for aspect in aspects:
            inputs = self.tokenizer(
                text,
                aspect,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                pred_idx = torch.argmax(probs, dim=-1).item()
                confidence = probs[0][pred_idx].item()

            # hugging face 
            label_map = getattr(self.model.config, "id2label", {0: "negative", 1: "neutral", 2: "positive"})
            sentiment = label_map.get(pred_idx, "neutral").lower()

            results.append(
                AspectSentiment(
                    aspect=aspect,
                    sentiment=sentiment,
                    confidence=confidence,
                    text_span=(doc.text.find(aspect), doc.text.find(aspect) + len(aspect))
                )
            )

        return results
