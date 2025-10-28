# 🧠 LLM-Sentiment — Aspect-Based Sentiment Analysis (ABSA)

## Authors
 Khalil Arinla, Sebastian Gondek (LLM Sentiment Project 4)

## 📘 Overview
This project implements three complementary approaches to **Aspect-Based Sentiment Analysis (ABSA)** — a Natural Language Processing technique that identifies specific aspects in text (e.g., *pizza*, *service*) and determines the sentiment expressed toward each one (*positive*, *negative*, *neutral*).

All implementations share a **unified API** for easy comparison and evaluation.

| Implementation | Approach | Stack |
|----------------|-----------|--------|
| **LexiconABSA** | Rule-based (linguistic & sentiment lexicon) | spaCy + VADER |
| **ML_ABSA** | Transformer-based | Hugging Face (DeBERTa) + PyTorch |
| **LLMABSA** | Large Language Model prompting | Ollama (Llama 3) |

---

## 🧩 Repository Structure
``` 
LLM-Sentiment/
├─ data/
│ └─ test_samples.json
├─ doc/
│ └─ report.pdf
├─ notebooks/
│ ├─ comparison.ipynb
│ └─ exploration.ipynb
├─ src/
│ ├─ init.py
│ ├─ api.py
│ ├─ base.py
│ ├─ lexicon_absa.py
│ ├─ llm_absa.py
│ ├─ transformer_absa.py
│ └─ utils.py
├─ tests/
│ ├─ test_lexicon_absa_basic.py
│ ├─ test_lexicon_absa_aspects.py
│ ├─ test_llm_absa.py
│ └─ test_transformer_absa.py
├─ pytest.ini
├─ requirements.txt
└─ README.md
```



---

## ⚙️ Environment Compatibility

| Component | Python 3.11 | Python 3.12 | Python 3.13 |
|------------|-------------|-------------|-------------|
| **LexiconABSA** | ✅ | ✅ | ✅ |
| **LLMABSA** | ✅ | ✅ | ✅ |
| **TransformerABSA** | ✅ | ✅ | ⚠️ *Skipped (Torch not yet supported)* |

> On Python 3.13, Transformer-based ABSA automatically skips — Lexicon + LLM run normally.

---

## 🚀 Quick Start

### 1️⃣ Create & Activate Virtual Env
```
bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

## Install Dependencies
``` 
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Usage Examples

### Lexicon-Based
``` 
from src.lexicon_absa import LexiconABSA

an = LexiconABSA()
text = "The pizza was delicious but the service was terrible."
print(an.analyze(text))
```

### Transformer-Based (Python ≤ 3.12 only)
``` 
from src.transformer_absa import ML_ABSA

an = ML_ABSA()
print(an.analyze("The food was great but delivery was slow."))
```

### LLM-Based (Ollama)
``` 
from src.llm_absa import LLMABSA

an = LLMABSA(model="llama3")
text = "Battery lasts long but screen quality is poor."
print(an.analyze(text))
```


## Testing
``` 
pytest -q
```

## Design Notes

### LexiconABSA
``` 
Uses spaCy dependency parsing for aspect extraction

Applies VADER sentiment scoring with negation & modifiers

Returns aspect-wise aggregated sentiment
```

### TransformerABSA
``` 
Uses a pretrained DeBERTa ABSA model (yangheng/deberta-v3-base-absa-v1.1)

Requires PyTorch

Returns structured (aspect, sentiment, confidence)
```

### LLMABSA
``` 
Prompts local LLM (via Ollama) for JSON output

Cleans and parses results into AspectSentiment objects

Supports confidence normalization and basic validation
```
