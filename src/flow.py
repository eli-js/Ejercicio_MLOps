"""
Pipeline de orquestación usando Prefect.
Ejecuta: validate → train → evaluate → persist
Instalar: pip install prefect
Ejecutar : python flow.py

"""
from prefect import flow, task, get_run_logger
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


@task(name="load-and-validate", retries=2, retry_delay_seconds=5)
def task_load_validate():
    from data import load_data, validate_data
    logger = get_run_logger()
    df = load_data()
    validate_data(df)
    logger.info(f"Dataset shape: {df.shape}")
    return df.shape


@task(name="train-model", retries=1)
def task_train():
    from train import train
    logger = get_run_logger()
    acc = train()
    logger.info(f"Model accuracy: {acc:.4f}")
    return acc


@task(name="verify-artifact")
def task_verify():
    from config import MODEL_PATH
    from predict import Predictor
    logger = get_run_logger()

    predictor = Predictor(MODEL_PATH)
    sample = {
        "sepal_length": 6.3,
        "sepal_width":  2.9,
        "petal_length": 5.6,
        "petal_width":  1.8,
    }
    result = predictor.predict(sample)
    logger.info(f"Smoke-test prediction: {result[0]}")
    return result[0]


@flow(name="mlops-simple-pipeline", log_prints=True)
def ml_pipeline():
    shape     = task_load_validate()
    accuracy  = task_train(wait_for=[shape])
    label     = task_verify(wait_for=[accuracy])

    print(f"\n{'='*40}")
    print(f"  Pipeline complete ")
    print(f"  Accuracy  : {accuracy:.4f}")
    print(f"  Test pred : {label}")
    print(f"{'='*40}\n")


if __name__ == "__main__":
    ml_pipeline()
