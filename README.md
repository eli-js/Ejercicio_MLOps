# Proyecto MLOps

Pipeline completo de Machine Learning que incluye entrenamiento, inferencia, tracking, orquestación, monitorización y contenerización, siguiendo buenas prácticas de MLOps.


## Tecnologías utilizadas

- Machine Learning: scikit-learn (Random Forest)
- Tracking: MLflow  
- Orquestación: Prefect  
- API: FastAPI + Uvicorn  
- Monitorización: Prometheus + Grafana  
- Contenedores: Docker + docker-compose  



## Estructura del proyecto

project/
├── data/raw/data.csv        # Dataset (Iris)
├── models/                  # Modelos entrenados (no incluidos en el repo)
├── notebooks/               # Exploración y prototipos (opcional)
├── src/
│   ├── config.py            # Configuración del proyecto
│   ├── data.py              # Carga y preprocesado
│   ├── train.py             # Entrenamiento + logging
│   ├── predict.py           # Inferencia
│   └── flow.py              # Pipeline con Prefect
├── api/main.py              # API de inferencia
├── monitoring/              # Configuración Prometheus
├── docker/                  # Definición de contenedores
├── docker-compose.yml
├── requirements.txt



## Ejecución (orden recomendado)

### Ejecución local (sin Docker)

1. Instalar dependencias:
pip install -r requirements.txt

2. Entrenar modelo (OBLIGATORIO primero):
python src/train.py

Esto generará el modelo en la carpeta "models/".

3. Prueba de inferencia:
python src/predict.py

4. Lanzar API:
uvicorn api.main:app --reload

5. Ejecutar pipeline completo (opcional):
python src/flow.py



### Ejecución con Docker 

Construir y levantar todos los servicios:

docker-compose up --build

Servicios disponibles:

- API → http://localhost:8000
- MLflow → http://localhost:5000
- Prometheus → http://localhost:9090
- Grafana → http://localhost:3000



## API

Endpoints principales:

- GET / → comprobación básica  
- GET /health → estado del servicio  
- POST /predict → realizar predicción  

Ejemplo de uso:

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'



## Configuración

Los parámetros del proyecto se definen en:

src/config.py



## Buenas prácticas aplicadas

- Separación entre código productivo (src/) y exploración (notebooks/)
- Separación de entrenamiento e inferencia
- Uso de logging en entrenamiento (MLflow)
- Modularización del código
- Pipeline de orquestación (Prefect)
- Contenerización del servicio con Docker
- Monitorización de métricas (Prometheus + Grafana)


## Notas importantes

- El modelo NO se incluye en el repositorio porque se genera al ejecutar el entrenamiento (train.py), siguiendo buenas prácticas de MLOps.
- Para usar la API es necesario entrenar previamente el modelo.
- No se ha modificado la estructura original del proyecto para evitar incompatibilidades en la ejecución.
- El uso de Docker permite reproducir el entorno completo del proyecto.


## Monitorización

El sistema expone métricas para su consumo en Prometheus y visualización en Grafana, permitiendo:

- seguimiento de predicciones
- medición de latencias
- control de errores