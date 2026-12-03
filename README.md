# 🔍 ClaimLens

**Two-stage NLP system that reads a customer's first message, detects whether they want money back, and predicts whether the claim will lead to a refund.**

Built as the final project of the Le Wagon Data Science & AI bootcamp (batch 2026).

![ClaimLens app: the customer writes a message on the left, the company view shows the model results on the right](docs/claimlens_app.png)

---

## Table of contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Results](#results)
- [Data and labels](#data-and-labels)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Using the API](#using-the-api)
- [Limitations](#limitations)
- [Team](#team)

---

## The problem

Customer service teams receive thousands of messages a day. Some of them are requests for money back (refunds, returns, fee disputes), and those claims cost the company money. ClaimLens flags these claims from the customer's **first message**, so they can be routed to the right agent straight away.

## How it works

```
Customer message
      │
      ▼
┌─────────────────────────────┐
│ Model 1: claim intent        │  "Does the customer want money back?"
│ threshold 50%, recall first  │
└─────────────────────────────┘
      │ yes                      no → normal queue
      ▼
Customer adds more details
      │
      ▼
┌─────────────────────────────┐
│ Model 2: pre-approval        │  "Will this claim end with money going back?"
│ threshold 78%, precision     │
└─────────────────────────────┘
      │
      ▼
Flag for the agent + probability
```

Both models use the same approach:

1. **Light cleaning:** greetings and names removed, contractions expanded, lowercased. Stop words are kept.
2. **Embedding:** a pretrained sentence-transformer ([`all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)) turns each message into a 768-number meaning vector.
3. **Classifier:** a logistic regression trained on those vectors outputs a probability.
4. **Threshold:** each model has its own cut-off, chosen for the cost of a mistake at that step.

**Baseline:** a TF-IDF vectorizer with logistic regression on fully cleaned text. The sentence-transformer reached similar recall in cross-validation, but handled unseen phrasing better in manual tests (for example, "I have some questions about my order" is correctly not flagged as a refund request).

## Results

| Model | Question | Threshold | Main score |
|---|---|---|---|
| Model 1: claim intent | Does the customer want money back? | 50% | **91% recall:** finds 91 out of 100 customers who want money back |
| Model 2: pre-approval | Will the claim lead to money back? | 78% | **75% precision and recall:** right in 75 out of 100 approvals |

Scores are evaluated with 5-fold stratified cross-validation on the train + dev split, and confirmed once on the held-out test split.

**Why these thresholds:**
- **Model 1 favours recall:** missing a customer who wants money back is worse than an extra check by an agent.
- **Model 2 favours precision:** saying "approved" too easily costs the company money.

## Data and labels

- **Dataset:** [ABCD (Action-Based Conversations Dataset)](https://github.com/asappresearch/abcd), about 10,000 customer service chats with official train / dev / test splits.
- **Input (X):** the customer's first messages, up to the first agent reply after real content. We never use the rest of the chat as input, because it contains the outcome (data leakage).
- **Label model 1 (`refund_intent`):** 1 if the chat's subflow is a money-related topic (refunds, returns, billing disputes, mystery fees…), or if the chat contains a money action.
- **Label model 2 (`intent_approved`):** 1 if an agent performed a money action in the chat: a refund, a removed fee, a credit, a cancellation or an accepted return. These are detected from the agent action texts (e.g. `"Order has been updated with waive fee."`).

All label rules live in [`src/claimlens/data.py`](src/claimlens/data.py).

## Project structure

```
ClaimLens/
├── api/
│   └── fast.py               # FastAPI app: /predict and /more_context endpoints
├── src/claimlens/
│   ├── data.py               # Loading, message extraction, cleaning, label rules
│   ├── embeddings.py         # Sentence-transformer wrapper (embed_texts)
│   └── y_predict.py          # Loads the saved models and makes predictions
├── notebooks/                # Training and evaluation, one notebook per model
├── models/                   # Saved classifiers and thresholds (.joblib)
├── raw_data/                 # abcd_v1.1.json (not in git, see below)
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Getting started

**Requirements:** Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Clone the repository
git clone https://github.com/MUlbing/ClaimLens.git
cd ClaimLens

# 2. Install the dependencies (creates .venv)
uv sync

# 3. Download the ABCD data into raw_data/
#    https://github.com/asappresearch/abcd → data/abcd_v1.1.json.gz (unzip it)

# 4. Start the API locally
uv run uvicorn api.fast:app --reload
```

The API now runs at `http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` for interactive documentation.

To retrain the models, run the notebooks in `notebooks/` in order. They save the classifiers and thresholds to `models/`.

## Using the API

| Endpoint | Parameter | Returns |
|---|---|---|
| `GET /predict` | `customer_message` | Refund intent (Yes/No) and its probability |
| `GET /more_context` | `customer_message` (first message + extra details) | Money back (Yes/No) and its probability |

**Example:**

```bash
curl "http://127.0.0.1:8000/predict?customer_message=I%20would%20like%20a%20refund,%20I%20never%20received%20my%20socks"
```

```json
{
  "Refund Intent": "Yes",
  "Refund Intent Probability": 0.8
}
```

The API is deployed on Google Cloud Run and used by a Streamlit frontend with two sides: a **customer view**, where the message is written (with example buttons for damaged items, delivery and billing), and a **company view**, which shows each model's result and probability. A **test history** tab keeps every message tested in the session. https://github.com/MUlbing/claimlens-frontend

## Limitations

- **Scripted data:** ABCD chats are written by crowd workers following scenarios. Real customers phrase things more freely. Messages that only describe a problem ("my package never arrived") are sometimes missed.
- **Labels follow the dataset's topics:** a customer asking about a late order is labelled as "shipping" in ABCD, even if they also mention a refund.
- **Model 2 is a flag, not a decision:** its precision is too low to approve refunds automatically. It helps agents prioritise, but a human makes the final call.

## Team

- Finn Chen
- Marianela Ulbing
- Bang Liu
- Oscar Alawi

Built at [Le Wagon](https://www.lewagon.com/), Data Science & AI bootcamp, 2026.
