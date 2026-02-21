# Sentiment Analysis API 🎭

Production-ready sentiment analysis service using DistilBERT + FastAPI.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## ✨ Features

- **High Accuracy**: ~89% accuracy using fine-tuned DistilBERT
- **Fast Inference**: <200ms latency with Redis caching
- **Scalable**: Containerized with Docker
- **Production-Ready**: Error handling, logging, rate limiting, health checks
- **Well-Documented**: Auto-generated Swagger docs at `/docs`

---

## 🏗️ Architecture

```
Client → FastAPI (Port 8000) → Redis Cache → DistilBERT Model → SQLite/Postgres
```

---

## 📦 Installation

### Local Development

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/sentiment-analysis-api.git
cd sentiment-analysis-api

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (first time only)
python scripts/train.py --model baseline    # Fast (~1 min)
python scripts/train.py --model bert        # Better accuracy (~30 min, GPU recommended)

# 5. Run the server
uvicorn src.api.main:app --reload
```

Visit **http://localhost:8000/docs** for the interactive API docs.

### Docker

```bash
docker-compose up --build
```

---

## 📖 API Reference

### `POST /predict` — Single prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing!"}'
```

**Response:**
```json
{
  "text": "This product is absolutely amazing!",
  "sentiment": "positive",
  "confidence": 0.97,
  "positive_probability": 0.97,
  "negative_probability": 0.03,
  "cached": false
}
```

### `POST /batch` — Batch prediction (up to 100 texts)

```bash
curl -X POST "http://localhost:8000/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great product!", "Terrible experience."]}'
```

### `GET /health` — Health check

```bash
curl http://localhost:8000/health
```

---

## 🧪 Testing

```bash
pytest tests/ -v --cov=src --cov-report=html
```

---

## 📊 Performance

| Metric    | Baseline (TF-IDF) | BERT (DistilBERT) |
|-----------|------------------:|------------------:|
| Accuracy  | ~83%              | ~89%              |
| Precision | ~82%              | ~88%              |
| Recall    | ~83%              | ~89%              |
| F1        | ~82%              | ~89%              |
| Latency   | ~20ms             | ~180ms (50ms cached) |

---

## 🚀 Deployment (AWS EC2)

```bash
# SSH into your EC2 instance
ssh -i your-key.pem ubuntu@your-ec2-ip

# Install Docker
sudo apt update && sudo apt install docker.io docker-compose -y
sudo usermod -aG docker ubuntu

# Clone and run
git clone https://github.com/yourusername/sentiment-analysis-api.git
cd sentiment-analysis-api
docker-compose up -d
```

---

## 👨‍💻 Author

Your Name — [LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/yourusername)

## 📝 License

MIT License
