import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path
import logging

from config import DATA_PATH, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Carga los datos en bruto en formato CSV"""
    logger.info(f"Cargando datos desde {path}")
    df = pd.read_csv(path)
    logger.info(f"Datos cargados: {len(df)} filas, {df.shape[1]} columnas")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Verificaciones básicas de calidad de datos."""
    assert TARGET_COLUMN in df.columns, f"Falta la columna objetivo: {TARGET_COLUMN}"
    null_counts = df.isnull().sum()
    if null_counts.any():
        logger.warning(f"Se encontraron valores nulos:\n{null_counts[null_counts > 0]}")
    logger.info("Validación de datos completada ✓")


def preprocess(df: pd.DataFrame):
    """
    Codifica la variable objetivo y escala las variables de entrada.
    Devuelve X_train, X_test, y_train, y_test, feature_names, label_encoder
    """
    df = df.copy()

    # Encode target label
    le = LabelEncoder()
    df[TARGET_COLUMN] = le.fit_transform(df[TARGET_COLUMN])

    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].values
    y = df[TARGET_COLUMN].values

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info(
        f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples"
    )
    return X_train, X_test, y_train, y_test, feature_cols, le, scaler


if __name__ == "__main__":
    df = load_data()
    validate_data(df)
    X_train, X_test, y_train, y_test, features, le, scaler = preprocess(df)
    print("Feature columns:", features)
    print("Classes:", list(le.classes_))
