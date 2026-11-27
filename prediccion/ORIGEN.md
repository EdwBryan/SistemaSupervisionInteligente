# Código del grupo PREDICCIÓN

La carpeta `prediccion/backend/` es una copia del repositorio del grupo PREDICCIÓN:

- Repositorio: https://github.com/alessandrorr1007-debug/Prediccion_GD
- Versión copiada: commit 44b4de4 (2026-11-26, entrega final fase 13C)

Para actualizarla, se reemplaza `prediccion/backend/` por la versión nueva de su repositorio y se vuelven
a aplicar los ajustes de integración de `entrenamiento_prediccion/predictor.py` (marcados con `[INTEGRACION]`):

1. Filtro de personas reales: una mano o un brazo que entra al cuadro no cuenta como alumno
   (se exige ver la cabeza y un tamaño mínimo; confianza de YOLO pose 0.45).
2. Modelos Haar: OpenCV 5 ya no los trae; se buscan en `assets/haarcascades/`, y si faltan,
   la predicción no se cae.

La conexión con IMAGEN está en `integracion/prediccion.py` (fuera de esta carpeta), que comparte con
PREDICCIÓN el modelo `best.pt` de VIDEO a través de `predictor.YOLO_BEST`.

`modelo_ia/yolo11n-pose.pt` es el modelo oficial de pose de Ultralytics que usa su
`predictor.py` (y el difuminado de rostros de `integracion/privacidad.py`); se descarga de
https://github.com/ultralytics/assets.
