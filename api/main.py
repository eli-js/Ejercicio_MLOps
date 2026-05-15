"""
FastAPI inference service with Prometheus metrics.
Run: uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import time
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from predict import Predictor
from config import MODEL_PATH

# ── App 
app = FastAPI(
    title="Ejercicio MLOps Inference API",
    description="Iris project",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus metrics
PREDICT_COUNTER = Counter(
    "predictions_total", "Total prediction requests", ["label"]
)
LATENCY_HISTOGRAM = Histogram(
    "prediction_latency_seconds", "Prediction latency in seconds"
)
ERROR_COUNTER = Counter(
    "prediction_errors_total", "Total prediction errors"
)

# ── Modelo  
_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(MODEL_PATH)
    return _predictor


# ── Schemas 
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., example=5.1)
    sepal_width:  float = Field(..., example=3.5)
    petal_length: float = Field(..., example=1.4)
    petal_width:  float = Field(..., example=0.2)


class PredictionResponse(BaseModel):
    label:       str
    probability: dict[str, float]
    latency_ms:  float


# ── Routes 
@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "service": "mlops-simple"}


@app.get("/health", tags=["health"])
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(features: IrisFeatures):
    t0 = time.perf_counter()
    try:
        predictor = get_predictor()
        data = features.model_dump()
        label  = predictor.predict(data)[0]
        probas = predictor.predict_proba(data)[0]
        latency = (time.perf_counter() - t0) * 1000

        PREDICT_COUNTER.labels(label=label).inc()
        LATENCY_HISTOGRAM.observe(latency / 1000)

        return PredictionResponse(
            label=label,
            probability=probas,
            latency_ms=round(latency, 3),
        )
    except FileNotFoundError as e:
        ERROR_COUNTER.inc()
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        ERROR_COUNTER.inc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", tags=["monitoring"])
def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", tags=["model"])
def model_info():
    predictor = get_predictor()
    return {
        "features": predictor.features,
        "classes":  list(predictor.label_encoder.classes_),
        "model_type": type(predictor.model).__name__,
    }
