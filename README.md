# 🤖 AI DevOps Pipeline

A production-ready AI/ML DevOps pipeline with automated training, evaluation, deployment, and monitoring using GitHub Actions, Docker, and FastAPI.

---

## 📁 Project Structure

```
ai-devops-pipeline/
├── .github/
│   └── workflows/
│       ├── ci-cd.yml          # Main CI/CD pipeline
│       └── model-retrain.yml  # Scheduled model retraining
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI application entry point
│   ├── model.py               # ML model loading & inference
│   └── utils.py               # Helper utilities
├── scripts/
│   ├── train.py               # Model training script
│   └── evaluate.py            # Model evaluation script
├── tests/
│   ├── __init__.py
│   ├── test_main.py           # API endpoint tests
│   └── test_model.py          # Model unit tests
├── monitoring/
│   └── prometheus.yml         # Prometheus config
├── docker/
│   ├── Dockerfile             # Production Docker image
│   └── docker-compose.yml     # Local dev environment
├── data/
│   └── .gitkeep
├── requirements.txt
├── setup.py
├── .env.example
└── README.md
```

---

## 🚀 Features

- **FastAPI** REST API for model inference
- **GitHub Actions** CI/CD pipeline (lint → test → build → deploy)
- **Docker & Docker Compose** for containerized deployment
- **Automated model training & evaluation** scripts
- **Prometheus + Grafana** monitoring hooks
- **Pytest** test suite with coverage reporting
- **Scheduled retraining** workflow via GitHub Actions cron

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- Git

### 1. Clone the repo

```bash
git clone https://github.com/RahulSinha9/ai-devops-pipeline.git
cd ai-devops-pipeline
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your values
```

---

## 🏃 Running Locally

### Option A — Python directly

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Option B — Docker Compose

```bash
docker compose -f docker/docker-compose.yml up --build
```

API docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## 🤖 Model Training & Evaluation

### Train the model

```bash
python scripts/train.py --epochs 10 --lr 0.001 --output models/
```

### Evaluate the model

```bash
python scripts/evaluate.py --model models/model.pkl --data data/test.csv
```

---

## 🔄 CI/CD Pipeline Overview

```
Push to main / PR
       │
       ▼
  ┌─────────────┐
  │  Lint & Format│  (flake8, black)
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  Run Tests   │  (pytest + coverage)
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  Build Docker│  (docker build)
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  Push to GHCR│  (ghcr.io registry)
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │   Deploy     │  (SSH / Render / Railway)
  └─────────────┘
```

---

## 📡 API Endpoints

| Method | Endpoint       | Description               |
|--------|----------------|---------------------------|
| GET    | `/`            | Health check              |
| GET    | `/health`      | Detailed health status    |
| POST   | `/predict`     | Run model inference       |
| GET    | `/metrics`     | Prometheus metrics        |
| GET    | `/model/info`  | Current model metadata    |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [1.2, 3.4, 5.6, 7.8]}'
```

### Example Response

```json
{
  "prediction": 1,
  "confidence": 0.94,
  "model_version": "v1.0.0",
  "inference_time_ms": 12.3
}
```

---

## 📊 Monitoring

Prometheus metrics are exposed at `/metrics`. To start the full monitoring stack:

```bash
docker compose -f docker/docker-compose.yml --profile monitoring up
```

Then open:
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin/admin)

---

## 🔐 Environment Variables

| Variable            | Description                     | Default       |
|---------------------|---------------------------------|---------------|
| `APP_ENV`           | Environment (dev/prod)          | `dev`         |
| `MODEL_PATH`        | Path to trained model file      | `models/`     |
| `LOG_LEVEL`         | Logging verbosity               | `INFO`        |
| `API_KEY`           | Optional API key for auth       | `None`        |
| `MAX_WORKERS`       | Uvicorn worker count            | `1`           |

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m "feat: add my feature"`
4. Push the branch: `git push origin feature/my-feature`
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
