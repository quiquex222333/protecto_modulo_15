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

## Despliegue academico en SageMaker

La inferencia se despliega como un endpoint Serverless. El entrenamiento continua siendo local para mantener el proyecto simple y evitar SageMaker Pipelines y Model Registry.

Genera el artefacto que consume el stack CDK:

```bash
venv/bin/python -m unittest discover -s tests -v
./scripts/package_model.sh
```

El resultado `models/model.tar.gz` contiene el JSON portable y `code/inference.py`. El repositorio de infraestructura lo publica automaticamente como un asset de CDK, crea el modelo y el endpoint Serverless, y autoriza a la Lambda de ML para invocarlo.

La respuesta de SageMaker conserva `cluster`, `profile`, `distance`, `modelVersion` y `trainedAt`, por lo que no es necesario modificar el frontend.

Para desplegar desde otra ubicacion, se puede indicar el artefacto explicitamente:

```bash
ML_MODEL_ARCHIVE=/ruta/model.tar.gz npm run cdk -- deploy
```

SageMaker genera costos mientras procesa solicitudes. Al terminar las pruebas academicas se recomienda ejecutar `cdk destroy`.

## Dataset

[`jojoker/singapore-airbnb`](https://www.kaggle.com/datasets/jojoker/singapore-airbnb) ("Singapore Airbnb", esquema clásico de Inside Airbnb — 7907 listings, con las 4 columnas requeridas nativamente: `price`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`), descargado automáticamente por el notebook vía `kagglehub`.

> Nota: el dataset originalmente referenciado en el Perfil de Proyecto ("Market Segmentation - Airbnb Asia-Pacific Listings") no contenía las 4 variables requeridas (es un dataset de series temporales de ocupación/revenue, sin `reviews_per_month` ni `calculated_host_listings_count`). Se reemplazó por `jojoker/singapore-airbnb`, que sí las tiene nativamente; el Perfil.pdf se actualiza para reflejar este cambio.
