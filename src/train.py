import pickle
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import mlflow
import mlflow.sklearn

from config import (
    MODEL_PATH, MODEL_TYPE, N_ESTIMATORS, MAX_DEPTH,
    RANDOM_STATE, MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT,
)
from data import load_data, validate_data, preprocess

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_model():
    """Instancia el modelo en base a la configuración"""
    if MODEL_TYPE == "random_forest":
        return RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
    elif MODEL_TYPE == "logistic_regression":
        return LogisticRegression(max_iter=500, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Tipo de modelo desconocido: {MODEL_TYPE}")


def evaluate(model, X_test, y_test, label_encoder):
    """Devuelve la precisión y el informe completo."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
    )
    cm = confusion_matrix(y_test, y_pred)
    return acc, report, cm


def train():
    """Pipeline completo de entrenamiento con seguimiento en MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    df = load_data()
    validate_data(df)
    X_train, X_test, y_train, y_test, features, le, scaler = preprocess(df)

    model = build_model()

    with mlflow.start_run():
        # Log params
        mlflow.log_param("model_type", MODEL_TYPE)
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("max_depth", MAX_DEPTH)
        mlflow.log_param("test_size", 0.2)

        logger.info("Training model …")
        model.fit(X_train, y_train)

        # Evaluate
        acc, report, cm = evaluate(model, X_test, y_test, le)
        logger.info(f"Accuracy: {acc:.4f}")
        logger.info(f"\n{report}")

        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, "model")

    # Persist model + metadata
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "scaler": scaler, "label_encoder": le, "features": features}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    logger.info(f"Modelo guardado en {MODEL_PATH}")

    return acc


if __name__ == "__main__":
    accuracy = train()
    print(f"\nEntrenamiento completo — precisión: {accuracy:.4f}")
