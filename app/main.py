"""
app/main.py — FastAPI application entry point
"""
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import PlainTextResponse

from app.model import ModelManager
from app.utils import get_settings, setup_logging

# ── Logging ──────────────────────────────────────────────────────────────────
setup_logging()
logger = logging.getLogger(__name__)
settings = get_settings()

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "api_requests_total", "Total API requests", ["method", "endpoint", "status"]
)
INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds", "Model inference latency in seconds"
)

# ── Model manager (singleton) ─────────────────────────────────────────────────
model_manager = ModelManager(model_path=settings.model_path)


# ── Lifespan (startup / shutdown) ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting AI DevOps Pipeline API...")
    model_manager.load()
    logger.info("✅ Model loaded successfully")
    yield
    logger.info("👋 Shutting down...")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI DevOps Pipeline API",
    description="Production-ready ML inference API with CI/CD pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    features: list[float]
    model_config = {"json_schema_extra": {"example": {"features": [1.2, 3.4, 5.6, 7.8]}}}


class PredictResponse(BaseModel):
    prediction: int | float
    confidence: float
    model_version: str
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    environment: str


# ── Auth (optional API key) ───────────────────────────────────────────────────
def verify_api_key(x_api_key: str | None = Header(default=None)):
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
def root():
    return {"message": "AI DevOps Pipeline API is running 🚀", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    REQUEST_COUNT.labels(method="GET", endpoint="/health", status="200").inc()
    return HealthResponse(
        status="healthy",
        model_loaded=model_manager.is_loaded,
        model_version=model_manager.version,
        environment=settings.app_env,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(request: PredictRequest, _: str = Depends(verify_api_key)):
    if not model_manager.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()
    try:
        result = model_manager.predict(request.features)
    except Exception as exc:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="500").inc()
        logger.error("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed_ms = (time.perf_counter() - start) * 1000
    INFERENCE_LATENCY.observe(elapsed_ms / 1000)
    REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="200").inc()

    return PredictResponse(
        prediction=result["prediction"],
        confidence=result["confidence"],
        model_version=model_manager.version,
        inference_time_ms=round(elapsed_ms, 2),
    )


@app.get("/model/info", tags=["Model"])
def model_info():
    return model_manager.metadata


@app.get("/metrics", response_class=PlainTextResponse, tags=["Monitoring"])
def metrics():
    return generate_latest()
