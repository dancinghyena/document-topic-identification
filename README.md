# Document Analysis (Topic Identification)

Basic but complete NLP project that labels a customer review with one of five topics:

- Product Quality
- Shipping & Delivery
- Customer Service
- Pricing
- Packaging

Companies can use these labels to see which review themes should be improved first.

## Models

| Model | Role in this project |
| --- | --- |
| **RNN** | Recurrent encoder over word embeddings; last hidden state classifies the document. |
| **LSTM** | Same setup with long short-term memory cells to keep longer word context. |
| **GRU** | Gated recurrent unit variant of the same document classifier. |
| **HMM** | One discrete Hidden Markov Model per topic (Baum-Welch + forward algorithm); a review is assigned the topic with the highest likelihood. |
| **Transformer** | Small encoder with positional encodings, multi-head self-attention, mean pooling, and a linear topic head. |

All neural models share the same pipeline: tokenize → vocabulary IDs → embeddings → sequence model → softmax over topics.

## Setup

```bash
cd document-topic-identification
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train and compare

```bash
python main.py train
```

This trains all five models on `data/reviews.csv`, prints accuracy and a confusion matrix for each, and writes:

- `checkpoints/bundle.pt`
- `checkpoints/metrics.json`

Default training is CPU-friendly (small embeddings, 14 epochs).

## Predict a new document

```bash
python main.py predict --text "The courier left my box in the rain and it arrived a week late."
```

Each model prints a topic label and a confidence score.

## Project layout

```
document-topic-identification/
  data/reviews.csv      labeled customer reviews
  src/data.py           tokenization, vocabulary, dataset splits
  src/models.py         RNN, LSTM, GRU, Transformer, HMM
  src/train.py          training, evaluation, comparison tables
  main.py               train / predict CLI
```
