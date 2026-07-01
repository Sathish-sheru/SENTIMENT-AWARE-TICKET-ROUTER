# Sentiment Aware Ticket Router

Production-grade NLP ticket classification system that predicts customer support ticket priority using Machine Learning, MLflow, FastAPI, and Docker.

---

# Features

* NLP preprocessing pipeline
* TF-IDF feature engineering
* LinearSVC multi-class classification
* MLflow experiment tracking & model registry
* FastAPI inference API
* Swagger UI documentation
* Dockerized deployment
* Production-ready modular structure

---

# Tech Stack

* Python
* Scikit-Learn
* NLTK
* FastAPI
* MLflow
* Docker & Docker Compose
* Uvicorn

---

# Project Structure

```text
sentiment_ticket_router/
│
├── api/
├── data/
├── docker/
├── models/
├── monitoring/
├── shared_mlflow/
├── src/
├── requirements.txt
└── README.md
```

---

# ML Pipeline

```text
Customer Ticket
      ↓
Text Preprocessing
      ↓
TF-IDF Vectorization
      ↓
LinearSVC Model
      ↓
Priority Prediction
```

---

# Target Labels

| Priority | Encoded |
| -------- | ------- |
| Low      | 0       |
| Medium   | 1       |
| High     | 2       |
| Critical | 3       |

---

# Run with Docker

## Build & Start Services

```bash
docker compose -f docker/docker-compose.yml up --build -d
```

---

## Train Model

```bash
docker compose -f docker/docker-compose.yml run --rm api python -m src.train
```

---

## Start API

```bash
docker compose -f docker/docker-compose.yml up
```

---

# Swagger UI

```text
http://localhost:8000/docs
```

---

# MLflow UI

```text
http://localhost:5000
```

---

# API Example

## Request

```json
{
  "text": "My payment failed and I need urgent support"
}
```

## Response

```json
{
  "priority": "High"
}
```


