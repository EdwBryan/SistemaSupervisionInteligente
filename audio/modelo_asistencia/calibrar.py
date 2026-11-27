#!/usr/bin/env python3
"""Recalibra los umbrales del modelo ya entrenado con otra sesión (por
ejemplo, sesion2), sin volver a entrenar.

Uso:
    python calibrar.py --sesion sesion2
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asistencia import datos
from asistencia.audio import cargar_audio, recortar_silencio
from asistencia.clasificador import CLASE_DESCONOCIDO, ModeloAsistencia, calibrar_umbrales
from asistencia.config import cargar_config
from asistencia.embeddings import obtener_extractor

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sesion", required=True, help="Nombre de la sesión a usar para calibrar (ej. sesion2).")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = cargar_config(args.config)
    carpeta_salidas = config.ruta("rutas", "salidas")
    ruta_modelo = carpeta_salidas / "modelo.joblib"
    if not ruta_modelo.exists():
        print(f"No existe {ruta_modelo}. Ejecuta primero entrenar.py.")
        sys.exit(1)

    modelo: ModeloAsistencia = ModeloAsistencia.cargar(ruta_modelo)
    extractor = obtener_extractor(config, backend=modelo.backend_embeddings)

    carpeta_sesion = config.ruta("rutas", "grabaciones") / args.sesion
    manifiesto = datos.construir_manifiesto(carpeta_sesion, args.sesion)
    manifiesto = manifiesto[manifiesto["tipo"] == "presente"]
    if manifiesto.empty:
        print(f"No se encontraron audios de tipo 'presente' en {carpeta_sesion}.")
        sys.exit(1)

    frecuencia_hz = config.get("audio", "frecuencia_hz", default=16000)
    vectores, etiquetas = [], []
    for _, fila in tqdm(list(manifiesto.iterrows()), desc="calculando vectores"):
        audio = cargar_audio(Path(fila["ruta"]), frecuencia_hz)
        if config.get("audio", "recortar_silencio", default=True):
            audio = recortar_silencio(
                audio,
                frecuencia_hz,
                umbral_silencio_db=config.get("audio", "umbral_silencio_db", default=35),
                margen_s=config.get("audio", "margen_s", default=0.3),
                largo_minimo_s=config.get("audio", "largo_minimo_s", default=0.5),
            )
        vectores.append(extractor.extraer(audio))
        etiquetas.append(fila["estudiante"] if fila["estudiante"] in modelo.centroides else CLASE_DESCONOCIDO)

    X = np.vstack(vectores)
    y = np.array(etiquetas)

    info = calibrar_umbrales(modelo, X, y, config.get("decision", "falsos_aceptados_max", default=0.01))

    marca_tiempo = time.strftime("%Y%m%d_%H%M%S")
    copia = carpeta_salidas / f"modelo_antes_de_calibrar_{marca_tiempo}.joblib"
    shutil.copy(ruta_modelo, copia)
    modelo.guardar(ruta_modelo)

    (carpeta_salidas / "informe_calibracion.json").write_text(
        json.dumps({"sesion": args.sesion, "umbrales": info}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nUmbrales recalibrados con '{args.sesion}': {info}")
    print(f"Copia del modelo anterior: {copia}")
    print(f"Modelo actualizado: {ruta_modelo}")


if __name__ == "__main__":
    main()
