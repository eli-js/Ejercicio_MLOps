import pickle
import numpy as np
import pandas as pd
import logging
from pathlib import Path

from config import MODEL_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Predictor:
    """Carga el modelo guardado y expone los métodos predict y predict_proba"""

    def __init__(self, model_path: Path = MODEL_PATH):
        self._load(model_path)

    def _load(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(
                f"Modelo no encontrado en {path}. Ejecute train.py primero."
            )
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        self.model        = bundle["model"]
        self.scaler       = bundle["scaler"]
        self.label_encoder = bundle["label_encoder"]
        self.features     = bundle["features"]
        logger.info(f"Modelo cargado desde {path}")

    def _to_array(self, data: dict | pd.DataFrame) -> np.ndarray:
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        return self.scaler.transform(data[self.features].values)

    def predict(self, data: dict | pd.DataFrame) -> list[str]:
        X = self._to_array(data)
        encoded = self.model.predict(X)
        return self.label_encoder.inverse_transform(encoded).tolist()

    def predict_proba(self, data: dict | pd.DataFrame) -> list[dict]:
        X = self._to_array(data)
        probs = self.model.predict_proba(X)
        classes = self.label_encoder.classes_
        return [dict(zip(classes, p)) for p in probs]


# ── Standalone demo ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    predictor = Predictor()

    sample = {
        "sepal_length": 5.1,
        "sepal_width":  3.5,
        "petal_length": 1.4,
        "petal_width":  0.2,
    }

    label  = predictor.predict(sample)
    probas = predictor.predict_proba(sample)
    print(f"Predicción : {label[0]}")
    print(f"Probabilidad: {probas[0]}")
