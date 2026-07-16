# Módulo de Clustering K-Means — Segmentación de Mercado

Modelo de Machine Learning No Supervisado (K-Means) para segmentar alojamientos tipo Airbnb en perfiles de mercado (lujo, económico, alta rotación, etc.), a partir de 4 variables: `price`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`.

## Repositorios relacionados

- [Infraestructura y guia completa de ejecucion](https://github.com/quiquex222333/airbnb_group_infrastruture)
- [Servicios e inferencia desplegable](https://github.com/quiquex222333/airbnb_group_back)
- [Frontend](https://github.com/quiquex222333/airbnb_group_front)

Este repositorio es la fuente de entrenamiento. El artefacto `models/kmeans_artifact.json` se versiona para produccion en `services/ml-service/src/kmeans_artifact.json` dentro del repositorio de servicios y se expone mediante `POST /v1/ml/predict`.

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

## Sobre SageMaker (paso futuro, no ejecutado)

Este proyecto **no ejecuta ningún recurso de AWS**. El código en `src/` está escrito para ser compatible con SageMaker Script Mode (entrenamiento) y con el contrato de inferencia de SageMaker (Batch Transform), de modo que desplegarlo a AWS en el futuro sea directo — pero esa ejecución queda fuera de esta iteración porque:

- El free tier de SageMaker dura solo 2 meses; después es pay-as-you-go.
- El equipo no cuenta actualmente con una cuenta AWS de pago.

Cuando haya presupuesto, el despliegue implicaría:

1. Subir `src/train.py`, `src/inference.py`, `src/preprocessing.py` y `requirements.txt` como entry points de un `SKLearn` Estimator del SDK de SageMaker.
2. Lanzar un training job apuntando al dataset en S3 (resultado del pipeline ETL, fuera de este spec).
3. Ejecutar un job de **Batch Transform** (no un endpoint en tiempo real) contra un export mensual de `ListingsTable`, coherente con el esquema de batch processing mensual definido en el perfil del proyecto.

## Dataset

[`jojoker/singapore-airbnb`](https://www.kaggle.com/datasets/jojoker/singapore-airbnb) ("Singapore Airbnb", esquema clásico de Inside Airbnb — 7907 listings, con las 4 columnas requeridas nativamente: `price`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`), descargado automáticamente por el notebook vía `kagglehub`.

> Nota: el dataset originalmente referenciado en el Perfil de Proyecto ("Market Segmentation - Airbnb Asia-Pacific Listings") no contenía las 4 variables requeridas (es un dataset de series temporales de ocupación/revenue, sin `reviews_per_month` ni `calculated_host_listings_count`). Se reemplazó por `jojoker/singapore-airbnb`, que sí las tiene nativamente; el Perfil.pdf se actualiza para reflejar este cambio.
