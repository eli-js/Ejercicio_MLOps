import os
from pathlib import Path

# ── Rutas 
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data" / "raw"
MODEL_DIR  = BASE_DIR / "models"
DATA_PATH  = DATA_DIR / "data.csv"
MODEL_PATH = MODEL_DIR / "model.pkl"

# ── Datos
TARGET_COLUMN   = "species"
TEST_SIZE       = 0.2
RANDOM_STATE    = 42

# ── Modelo
MODEL_TYPE      = "random_forest"   # "random_forest" | "logistic_regression"
N_ESTIMATORS    = 50
MAX_DEPTH       = 5

# ── API 
API_HOST        = os.getenv("API_HOST", "0.0.0.0")
API_PORT        = int(os.getenv("API_PORT", 8000))

# ── MLflow 
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT   = os.getenv("MLFLOW_EXPERIMENT", "mlops-simple")

# ── Prometheus
METRICS_PORT    = int(os.getenv("METRICS_PORT", 8001))
