# Módulo de Clustering K-Means — Segmentación de Mercado

Modelo de Machine Learning No Supervisado (K-Means) para segmentar alojamientos tipo Airbnb en perfiles de mercado (lujo, económico, alta rotación, etc.), a partir de 4 variables: `price`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`.

Este repositorio cubre únicamente el modelo (ver `specs/01-kmeans-clustering-model.md`). El pipeline de extracción DynamoDB→S3 y la integración con el frontend son objeto de otros repos/specs.

## Estructura

```
data/
  raw/          # dataset crudo descargado de Kaggle (gitignored)
  processed/    # dataset limpio, listo para entrenar (gitignored)
notebooks/
  01-eda-training.ipynb   # notebook autocontenido: EDA, selección de K, entrenamiento, demo de inferencia
src/
  preprocessing.py  # limpieza y escalado de features
  train.py           # entry point SageMaker Script Mode (entrenamiento)
  inference.py        # contrato SageMaker (model_fn/input_fn/predict_fn/output_fn)
models/
  kmeans_artifact.json  # artefacto portable versionado (centroides + scaler)
  *.joblib               # modelo/scaler serializados (gitignored, regenerables)
```

## Requisitos previos

1. Python 3.11 (o compatible) y `pip install -r requirements.txt`.
2. Credenciales de Kaggle para la descarga automática del dataset:
   - Genera un token en https://www.kaggle.com/settings/api ("Generate New Token").
   - Copia `.env.example` a `.env` y completa `KAGGLE_USERNAME` y `KAGGLE_KEY` con tus datos reales.
   - `.env` está en `.gitignore`; nunca subas credenciales reales al repo.

## Cómo correr el notebook

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01-eda-training.ipynb
```

El notebook es autocontenido (no importa nada de `src/`) y corre de punta a punta: descarga el dataset, hace EDA, calcula Elbow Method + Silhouette Score para elegir K, entrena el modelo final y corre una demo de inferencia local sobre registros sintéticos con forma de `ListingsTable` de DynamoDB.

## Cómo regenerar los artefactos vía script (equivalente al notebook)

```bash
# 1. Generar data/processed/listings_features.csv (ej. corriendo las celdas de EDA del notebook,
#    o con tu propio pipeline de extracción/limpieza)

# 2. Entrenar
python src/train.py --input data/processed/listings_features.csv --k 4

# Esto genera:
#   models/kmeans_model.joblib
#   models/scaler.joblib
#   models/kmeans_artifact.json
```

`src/inference.py` expone `model_fn`, `input_fn`, `predict_fn`, `output_fn` — el contrato estándar que espera un contenedor de inferencia de SageMaker (Script Mode). Puede importarse y probarse directamente en Python sin necesidad de AWS:

```python
from src.inference import model_fn, predict_fn

model = model_fn("models")
predict_fn([{"listing_id": "abc123", "price": 120.0, "reviews_per_month": 2.3,
             "calculated_host_listings_count": 5, "availability_365": 200}], model)
```

## Despliegue en AWS SageMaker (ejecutado)

> **Actualización:** el equipo consiguió créditos de AWS, por lo que este módulo **sí se desplegó en AWS**. La sección original de este README (que descartaba el despliegue por falta de presupuesto) quedó obsoleta y se reemplaza por lo siguiente.

El modelo entrenado (`src/train.py`, `src/inference.py`, `src/preprocessing.py`, `requirements.txt`) se subió como entry points de un `SKLearn` Estimator del SDK de SageMaker y se desplegó con `estimator.deploy(...)` como un **SageMaker Endpoint en tiempo real** (no Batch Transform, a diferencia del esquema batch mensual planteado originalmente en el Perfil de Proyecto).

La integración con el resto del sistema sigue el patrón de arquitectura del "Airbnb Clone":

1. El **Frontend (React/TypeScript)** no llama directo al endpoint de SageMaker; llama a **Amazon API Gateway**.
2. API Gateway enruta la petición a un **servicio dedicado** (agregado al repo de servicios del backend), que a su vez invoca el SageMaker Endpoint y devuelve la predicción de cluster.
3. La infraestructura de ese servicio (API Gateway + integración con el endpoint) está definida como código en el repositorio de **infrastructure** y se despliega mediante **AWS CDK**.

Con esto, el módulo de clustering queda expuesto end-to-end: `Front → API Gateway → Servicio → SageMaker Endpoint`, cerrando el ciclo de vida completo planteado en el Perfil de Proyecto (experimentación → despliegue → consumo desde el Admin Dashboard).

## Dataset

[`jojoker/singapore-airbnb`](https://www.kaggle.com/datasets/jojoker/singapore-airbnb) ("Singapore Airbnb", esquema clásico de Inside Airbnb — 7907 listings, con las 4 columnas requeridas nativamente: `price`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`), descargado automáticamente por el notebook vía `kagglehub`.

> Nota: el dataset originalmente referenciado en el Perfil de Proyecto ("Market Segmentation - Airbnb Asia-Pacific Listings") no contenía las 4 variables requeridas (es un dataset de series temporales de ocupación/revenue, sin `reviews_per_month` ni `calculated_host_listings_count`). Se reemplazó por `jojoker/singapore-airbnb`, que sí las tiene nativamente; el Perfil.pdf se actualiza para reflejar este cambio.