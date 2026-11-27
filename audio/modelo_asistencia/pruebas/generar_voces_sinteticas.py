#!/usr/bin/env python3
"""Genera voces artificiales (sonido armónico con tono y resonancias propias
de cada "estudiante") para probar el flujo del proyecto sin tener todavía
grabaciones reales. No sirve para medir calidad real.

Uso:
    python pruebas/generar_voces_sinteticas.py --salida /ruta/datos --estudiantes 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from asistencia.audio import guardar_wav

FRECUENCIA_HZ = 16000


def _armonico(f0: float, resonancias: list[float], duracion_s: float, rng: np.random.Generator) -> np.ndarray:
    n = int(duracion_s * FRECUENCIA_HZ)
    t = np.arange(n) / FRECUENCIA_HZ
    f0_variable = f0 * (1 + 0.03 * np.sin(2 * np.pi * 3 * t) + rng.normal(0, 0.01, n))
    fase = 2 * np.pi * np.cumsum(f0_variable) / FRECUENCIA_HZ
    señal = np.zeros(n)
    for k, amplitud in enumerate(resonancias, start=1):
        señal += amplitud * np.sin(k * fase)
    envolvente = np.clip(np.minimum(t, duracion_s - t) * 8, 0, 1)
    señal = señal * envolvente
    señal += rng.normal(0, 0.01, n)
    pico = np.max(np.abs(señal)) + 1e-9
    return (0.8 * señal / pico).astype(np.float32)


def _parametros_estudiante(indice: int, rng: np.random.Generator) -> dict:
    return {
        "f0": float(rng.uniform(100, 220)),
        "resonancias": [float(rng.uniform(0.3, 1.0)) for _ in range(4)],
    }


def _filtro_dispositivo(señal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    corte_bajo = rng.uniform(80, 250)
    corte_alto = rng.uniform(3500, 6500)
    sos = butter(4, [corte_bajo, corte_alto], btype="bandpass", fs=FRECUENCIA_HZ, output="sos")
    return sosfilt(sos, señal).astype(np.float32)


def generar_sesion(
    carpeta_sesion: Path, estudiantes: list[dict], sesion: str, rng: np.random.Generator, con_ruido_extra: bool
) -> None:
    for i, params in enumerate(estudiantes):
        slug = f"estudiante_sintetico_{i:02d}"
        carpeta = carpeta_sesion / slug
        carpeta.mkdir(parents=True, exist_ok=True)

        archivos = []
        for j in range(1, 9):
            duracion = rng.uniform(0.6, 1.8)
            señal = _armonico(params["f0"], params["resonancias"], duracion, rng)
            if con_ruido_extra:
                señal = _filtro_dispositivo(señal, rng)
                señal = señal + rng.normal(0, 0.03, len(señal)).astype(np.float32)
            nombre = f"presente_{j:02d}.wav"
            guardar_wav(carpeta / nombre, señal, FRECUENCIA_HZ)
            archivos.append(nombre)
        for j in range(1, 3):
            duracion = rng.uniform(3.0, 5.0)
            señal = _armonico(params["f0"], params["resonancias"], duracion, rng)
            if con_ruido_extra:
                señal = _filtro_dispositivo(señal, rng)
            nombre = f"frase_{j:02d}.wav"
            guardar_wav(carpeta / nombre, señal, FRECUENCIA_HZ)
            archivos.append(nombre)
        for j in range(1, 3):
            duracion = rng.uniform(1.5, 3.0)
            señal = _armonico(params["f0"], params["resonancias"], duracion, rng)
            if con_ruido_extra:
                señal = _filtro_dispositivo(señal, rng)
            nombre = f"nombre_{j:02d}.wav"
            guardar_wav(carpeta / nombre, señal, FRECUENCIA_HZ)
            archivos.append(nombre)

        meta = {
            "nombre_original": f"Estudiante Sintético {i:02d}",
            "sesion": sesion,
            "consentimiento": {"aceptado": True, "fecha_hora": "2026-01-01T00:00:00Z", "texto": "sintético"},
            "dispositivo": {"deviceId": f"dispositivo_sintetico_{i % 3}"},
            "archivos": archivos,
        }
        (carpeta / "metadatos.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def generar_desconocidos(carpeta: Path, cantidad: int, rng: np.random.Generator) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    for i in range(cantidad):
        duracion = rng.uniform(0.5, 2.0)
        n = int(duracion * FRECUENCIA_HZ)
        señal = rng.normal(0, 0.2, n).astype(np.float32)
        guardar_wav(carpeta / f"desconocido_{i:03d}.wav", señal, FRECUENCIA_HZ)


def generar_asistencia_continua(ruta: Path, estudiantes: list[dict], rng: np.random.Generator) -> None:
    fragmentos = []
    for params in estudiantes[:6]:
        fragmentos.append(np.zeros(int(rng.uniform(0.5, 1.5) * FRECUENCIA_HZ), dtype=np.float32))
        fragmentos.append(_armonico(params["f0"], params["resonancias"], rng.uniform(0.6, 1.2), rng))
    señal = np.concatenate(fragmentos)
    guardar_wav(ruta, señal, FRECUENCIA_HZ)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", required=True, help="Carpeta datos/ donde se generan los archivos.")
    parser.add_argument("--estudiantes", type=int, default=20)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.semilla)
    carpeta_datos = Path(args.salida)
    estudiantes = [_parametros_estudiante(i, rng) for i in range(args.estudiantes)]

    print(f"Generando sesión 1 (entrenamiento) para {args.estudiantes} estudiantes sintéticos...")
    generar_sesion(carpeta_datos / "grabaciones" / "sesion1", estudiantes, "sesion1", rng, con_ruido_extra=False)

    print("Generando sesión 2 (prueba, con más ruido y otro filtro de dispositivo)...")
    generar_sesion(carpeta_datos / "grabaciones" / "sesion2", estudiantes, "sesion2", rng, con_ruido_extra=True)

    print("Generando voces desconocidas...")
    generar_desconocidos(carpeta_datos / "desconocidos", 12, rng)

    print("Generando grabación continua de 'asistencia'...")
    generar_asistencia_continua(carpeta_datos / "prueba_aula" / "asistencia.wav", estudiantes, rng)

    print(f"\nListo. Datos sintéticos en: {carpeta_datos}")


if __name__ == "__main__":
    main()
