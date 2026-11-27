#!/usr/bin/env python3
"""Entrena el modelo con la sesión de entrenamiento y lo valida.

Uso:
    python entrenar.py
    python entrenar.py --usar-todo
    python entrenar.py --backend mfcc --copias 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asistencia import datos
from asistencia.audio import cargar_audio, recortar_silencio
from asistencia.aumento import aplicar_aumento_aleatorio
from asistencia.clasificador import (
    CLASE_DESCONOCIDO,
    ModeloAsistencia,
    calcular_centroides,
    calibrar_umbrales,
    crear_clasificador,
)
from asistencia.config import cargar_config
from asistencia.embeddings import obtener_extractor
from asistencia.metricas import calcular_metricas, exactitud_por_estudiante, matriz_confusion

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def cargar_preprocesado(ruta: str, config) -> np.ndarray:
    frecuencia_hz = config.get("audio", "frecuencia_hz", default=16000)
    audio = cargar_audio(Path(ruta), frecuencia_hz)
    if config.get("audio", "recortar_silencio", default=True):
        audio = recortar_silencio(
            audio,
            frecuencia_hz,
            umbral_silencio_db=config.get("audio", "umbral_silencio_db", default=35),
            margen_s=config.get("audio", "margen_s", default=0.3),
            largo_minimo_s=config.get("audio", "largo_minimo_s", default=0.5),
        )
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--backend", default=None, help="Sobrescribe el extractor de embeddings (ecapa o mfcc).")
    parser.add_argument("--copias", type=int, default=None, help="Sobrescribe las copias de aumento por audio.")
    parser.add_argument("--usar-todo", action="store_true", help="Entrena con todo, sin reservar validación.")
    args = parser.parse_args()

    config = cargar_config(args.config)
    semilla = config.get("semilla", default=42)
    rng = np.random.default_rng(semilla)

    carpeta_grabaciones = config.ruta("rutas", "grabaciones")
    sesion_entrenamiento = config.get("rutas", "sesion_entrenamiento", default="sesion1")
    carpeta_sesion = carpeta_grabaciones / sesion_entrenamiento
    carpeta_salidas = config.ruta("rutas", "salidas")
    carpeta_salidas.mkdir(parents=True, exist_ok=True)

    manifiesto = datos.construir_manifiesto(carpeta_sesion, sesion_entrenamiento)
    if manifiesto.empty:
        print(
            f"No se encontraron grabaciones en {carpeta_sesion}.\n"
            "Copia ahí la carpeta 'grabaciones/' que genera la página de enrolamiento "
            "(sección 2 de modelo_asistencia_voz.md) y vuelve a ejecutar este script."
        )
        return

    clips_por_estudiante = config.get("validacion", "clips_por_estudiante", default=2)
    if args.usar_todo:
        entrenamiento, validacion, avisos = manifiesto, manifiesto.iloc[0:0], []
    else:
        entrenamiento, validacion, avisos = datos.particion_entrenamiento_validacion(
            manifiesto, clips_por_estudiante, semilla
        )

    for aviso in avisos:
        print(f"Aviso: {aviso}")

    carpeta_desconocidos = config.ruta("rutas", "desconocidos")
    rutas_desconocidos = datos.cargar_lista_desconocidos(carpeta_desconocidos)
    min_desconocidos = config.get("decision", "min_desconocidos", default=10)
    usar_desconocidos = len(rutas_desconocidos) >= min_desconocidos
    rutas_desc_validacion: list[str] = []
    if rutas_desconocidos and not usar_desconocidos:
        print(
            f"Aviso: hay {len(rutas_desconocidos)} audio(s) en {carpeta_desconocidos}, menos que el "
            f"mínimo configurado ({min_desconocidos}); no se crea la clase '{CLASE_DESCONOCIDO}'."
        )

    print(f"Entrenamiento: {len(entrenamiento)} audios de {entrenamiento['estudiante'].nunique()} estudiantes.")
    print(f"Validación: {len(validacion)} audios de {validacion['estudiante'].nunique()} estudiantes.")

    extractor = obtener_extractor(config, backend=args.backend)
    print(f"Extractor de huella de voz: {extractor.nombre}")

    print("\nCargando y preprocesando audios de entrenamiento...")
    audios_entrenamiento: dict[int, np.ndarray] = {}
    audios_por_estudiante: dict[str, list[int]] = {}
    for idx, fila in tqdm(list(entrenamiento.iterrows()), desc="cargando"):
        audios_entrenamiento[idx] = cargar_preprocesado(fila["ruta"], config)
        audios_por_estudiante.setdefault(fila["estudiante"], []).append(idx)

    frecuencia_hz = config.get("audio", "frecuencia_hz", default=16000)
    copias_por_audio = (
        args.copias if args.copias is not None else config.get("aumento", "copias_por_audio", default=4)
    )

    fragmentos_ruido = []
    carpeta_ruido = config.ruta("rutas", "ruido_aula")
    if carpeta_ruido.exists():
        for ruta_ruido in sorted(carpeta_ruido.glob("*.wav")):
            fragmentos_ruido.append(cargar_audio(ruta_ruido, frecuencia_hz))

    print(f"Generando vectores de entrenamiento (original + {copias_por_audio} copias aumentadas por audio)...")
    vectores_entrenamiento = []
    etiquetas_entrenamiento = []
    for idx, fila in tqdm(list(entrenamiento.iterrows()), desc="vectores"):
        audio = audios_entrenamiento[idx]
        estudiante = fila["estudiante"]
        otros_indices = [i for e, indices in audios_por_estudiante.items() if e != estudiante for i in indices]

        vectores_entrenamiento.append(extractor.extraer(audio))
        etiquetas_entrenamiento.append(estudiante)

        for _ in range(copias_por_audio):
            voces_otros = None
            if otros_indices:
                elegidos = rng.choice(otros_indices, size=min(4, len(otros_indices)), replace=False)
                voces_otros = [audios_entrenamiento[i] for i in elegidos]
            aumentado = aplicar_aumento_aleatorio(
                audio, frecuencia_hz, config, rng, voces_otros=voces_otros, fragmentos_ruido=fragmentos_ruido or None
            )
            vectores_entrenamiento.append(extractor.extraer(aumentado))
            etiquetas_entrenamiento.append(estudiante)

    if usar_desconocidos:
        print(f"Agregando {len(rutas_desconocidos)} audio(s) como clase '{CLASE_DESCONOCIDO}'...")
        corte = int(len(rutas_desconocidos) * 0.8)
        for ruta in rutas_desconocidos[:corte]:
            audio = cargar_preprocesado(ruta, config)
            vectores_entrenamiento.append(extractor.extraer(audio))
            etiquetas_entrenamiento.append(CLASE_DESCONOCIDO)
        rutas_desc_validacion = rutas_desconocidos[corte:]

    X_entrenamiento = np.vstack(vectores_entrenamiento)
    y_entrenamiento = np.array(etiquetas_entrenamiento)

    tipo_clasificador = config.get("clasificador", "tipo", default="logreg")
    print(f"\nEntrenando clasificador ({tipo_clasificador})...")
    pipeline = crear_clasificador(tipo_clasificador)
    pipeline.fit(X_entrenamiento, y_entrenamiento)

    centroides = calcular_centroides(X_entrenamiento, y_entrenamiento)
    modelo = ModeloAsistencia(
        clases=sorted(set(y_entrenamiento)),
        pipeline=pipeline,
        centroides=centroides,
        margen_candidatos=config.get("decision", "margen_candidatos", default=0.15),
        backend_embeddings=extractor.nombre,
        config_audio=config.get("audio", default={}) or {},
    )

    metricas: dict = {}
    if len(validacion) or rutas_desc_validacion:
        print("\nCalculando vectores de validación (sin aumentar)...")
        vectores_validacion = []
        etiquetas_validacion = []
        for _, fila in tqdm(list(validacion.iterrows()), desc="validación"):
            audio = cargar_preprocesado(fila["ruta"], config)
            vectores_validacion.append(extractor.extraer(audio))
            etiquetas_validacion.append(fila["estudiante"])
        for ruta in rutas_desc_validacion:
            audio = cargar_preprocesado(ruta, config)
            vectores_validacion.append(extractor.extraer(audio))
            etiquetas_validacion.append(CLASE_DESCONOCIDO)

        X_validacion = np.vstack(vectores_validacion)
        y_validacion = np.array(etiquetas_validacion)

        print("\nCalibrando umbrales con la validación...")
        if len(validacion) and validacion.groupby("estudiante").size().min() <= clips_por_estudiante:
            print(
                "Aviso: hay pocos audios por estudiante; los umbrales son provisionales. "
                "Recalibra con la sesión 2 usando calibrar.py."
            )
        info_calibracion = calibrar_umbrales(
            modelo, X_validacion, y_validacion, config.get("decision", "falsos_aceptados_max", default=0.01)
        )
        print(f"Umbrales calibrados: {info_calibracion}")

        filas_resultado = []
        for vector, etiqueta in zip(X_validacion, y_validacion):
            decision = modelo.decidir(vector)
            filas_resultado.append(
                {
                    "verdad": "" if etiqueta == CLASE_DESCONOCIDO else etiqueta,
                    "estudiante_marcado": decision["estudiante"] or "",
                    "decision": decision["decision"],
                }
            )
        tabla_resultados = pd.DataFrame(filas_resultado)
        metricas = calcular_metricas(tabla_resultados)
        matriz = matriz_confusion(tabla_resultados)
        exactitud_estudiante = exactitud_por_estudiante(tabla_resultados)

        (carpeta_salidas / "metricas_validacion.json").write_text(
            json.dumps({**metricas, "calibracion": info_calibracion}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        matriz.to_csv(carpeta_salidas / "matriz_confusion_validacion.csv", encoding="utf-8")
        exactitud_estudiante.to_csv(
            carpeta_salidas / "exactitud_por_estudiante_validacion.csv", index=False, encoding="utf-8"
        )
    else:
        print(
            "Aviso: no quedó ningún audio de validación (dataset muy chico o --usar-todo). "
            "No se calibraron umbrales ni se calcularon métricas; se usan los valores por defecto del modelo."
        )

    ruta_modelo = carpeta_salidas / "modelo.joblib"
    modelo.guardar(ruta_modelo)

    print("\n" + "=" * 60)
    print("RESUMEN DEL ENTRENAMIENTO")
    print("=" * 60)
    print(f"Modelo guardado en: {ruta_modelo}")
    print(f"Estudiantes en el modelo: {len(modelo.clases)}")
    if metricas:
        print(f"Exactitud de identificación (validación): {metricas['exactitud_identificacion']:.1%}")
        print(f"Falsos aceptados: {metricas['falsos_aceptados']:.1%}")
        print(f"Falsos rechazados: {metricas['falsos_rechazados']:.1%}")
        print(f"Repeticiones pedidas: {metricas['repeticiones_pedidas']:.1%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
