# Online Retail — Limpieza, RFM y Clustering

Análisis exploratorio, limpieza de datos y segmentación de clientes mediante métricas **RFM** y **K-Means** sobre el dataset [Online Retail (UCI Machine Learning Repository, ID 352)](https://archive.ics.uci.edu/dataset/352/online+retail). El procesamiento y transformación de datos se ha realizado utilizando **Polars** con el objetivo de probar y explorar esta librería.

## Estructura del proyecto

- `Descargar repo.py`: descarga el dataset original desde UCI ML Repository en `src/data.csv`.
- `formulas.py`: utilidades para clasificar códigos `StockCode`, agrupar por cliente, visualizar distribuciones/correlaciones y detectar outliers mediante rango intercuartílico (IQR).
- `limpieza y revision.ipynb`: exploración inicial, filtrado de productos válidos, tratamiento de cancelaciones/outliers y exportación de datos intermedios.
- `RFM y Clustering.ipynb`: cálculo de variables RFM, transformación (`log1p` + `StandardScaler`) y segmentación de clientes con K-Means.

## Uso rápido

1. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Descargar los datos:
   ```bash
   python "Descargar repo.py"
   ```
3. Ejecutar los notebooks en orden: `limpieza y revision.ipynb` y luego `RFM y Clustering.ipynb`.

## Próximos pasos

A futuro se prevé ampliar el proyecto realizando más contrastes de Machine Learning (comparativa con otros algoritmos de clustering y evaluación de modelos predictivos adicionales sobre el comportamiento de clientes).

## Palabras clave

`Python` · `Polars` · `EDA` · `Limpieza de datos` · `RFM` · `Clustering` · `K-Means` · `scikit-learn` · `Online Retail` · `Machine Learning`
