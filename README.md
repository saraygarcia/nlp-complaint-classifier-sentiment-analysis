# NLP Complaint Classifier 🏦

A deep learning project that automatically classifies banking customer complaints into 5 categories using Natural Language Processing — built with Keras/TensorFlow.

## Key Results

- **Model:** Neural network with Embedding layer + Dense layers (Keras)
- **Accuracy:** 100% on structured test data, with honest analysis of limitations on ambiguous texts
- **5 categories:** billing errors, fraud, service delays, customer service, financial products
- **Comparison:** Neural network (Embeddings) vs Classical ML (TF-IDF + Logistic Regression, Random Forest)

## Why This Matters

Large banks receive thousands of complaints daily. Manual classification is slow and inconsistent. An automatic classifier assigns each complaint to the correct category in milliseconds, enabling faster response times and better resource allocation.

## Project Structure

```
nlp-complaint-classifier/
│
├── data/
│   └── reclamos_bancarios.csv        # 3,000 complaints in Spanish
│
├── notebooks/
│   └── 01_exploracion_texto.ipynb    # Full NLP pipeline
│
├── outputs/
│   ├── 01_curvas_aprendizaje.png
│   └── 02_matriz_confusion_nlp.png
│
├── README.md
└── requirements.txt
```

## NLP Pipeline

### 1. Tokenization
Convert text to numerical sequences using Keras Tokenizer — each word gets a unique ID based on frequency.

### 2. Padding
Standardize all sequences to the same length (30 tokens) by adding zeros — neural networks require fixed-size inputs.

### 3. Embedding Layer
Each token ID maps to a 64-dimensional vector that captures semantic meaning. Unlike TF-IDF, embeddings understand that "charged" and "billed" are similar concepts.

### 4. Neural Network Architecture

```
Input (30 tokens)
  → Embedding (vocabulary × 64 dims)
  → GlobalAveragePooling1D
  → Dense (64 neurons, ReLU)
  → Dropout (30%)
  → Dense (5 neurons, Softmax) → Category prediction
```

### 5. Training
- 30 epochs, batch size 32
- Converged in ~5 epochs
- No overfitting detected (train and validation curves aligned)

## Categories

| Category | Description | Example |
|---|---|---|
| `cobro_indebido` | Unauthorized or duplicate charges | "Me cobraron dos veces la cuota de manejo" |
| `fraude` | Unrecognized transactions | "Alguien compró con mi tarjeta desde otra ciudad" |
| `demora_servicio` | Delays in processes or deliveries | "Llevo 2 meses esperando mi tarjeta" |
| `atencion_cliente` | Poor customer service | "He llamado 5 veces y nadie me resuelve" |
| `producto_financiero` | Product terms and conditions | "Me cambiaron la tasa sin avisarme" |

## Honest Limitations Analysis

The model achieves 100% on structured data but shows interesting behavior on ambiguous real-world-like texts:

- **"Me robaron la tarjeta y no me contestaron"** → classified as `atencion_cliente` (92.1%) instead of `fraude` — the complaint mixes two categories
- **"Necesito que me devuelvan mi plata"** → `cobro_indebido` (63.4%) — low confidence due to generic text
- **"No me dejan cancelar y me cobran cuota"** → `producto_financiero` (59.8%) — genuinely ambiguous

**Key insight:** Confidence below 70% is a reliable indicator of ambiguity. In production, low-confidence complaints should be routed to human agents.

## TF-IDF vs Embeddings

| Aspect | TF-IDF (Classical ML) | Embeddings (Neural Network) |
|---|---|---|
| Representation | Importance score per word | Semantic vector per word |
| Dimensions | 3,000 (one per vocabulary word) | 64 (compressed with meaning) |
| Understands synonyms | No | Yes |
| Understands word order | No | Partially |
| Best for | Clear patterns, limited vocabulary | Complex texts, rich vocabulary |

## Tech Stack

- **Python 3.13** — core language
- **TensorFlow 2.21 + Keras 3.15** — neural network
- **scikit-learn** — TF-IDF, classical models, metrics
- **pandas, numpy** — data manipulation
- **matplotlib, seaborn** — visualizations

## About

**Author:** Saray Garcia — Senior Analyst, Data & AI Risk @ Scotia GBS Colombia

**Portfolio:**
- [Project 1: Credit Default Predictor](https://github.com/saraygarcia/credit-default-predictor)
- [Project 2: Customer Segmentation](https://github.com/saraygarcia/customer-segmentation)
- [Project 3: WTA Tennis Analytics](https://github.com/saraygarcia/wta-tennis-analytics)
- [Project 4: Quant Investment Dashboard](https://github.com/saraygarcia/quant-investment-dashboard)
- **Project 5: NLP Complaint Classifier** (this repo)

**Contact:** [LinkedIn](https://linkedin.com/in/SARAYDGARCIAG) | [GitHub](https://github.com/saraygarcia)
