#!/usr/bin/env python3
"""Mide, con audios de prueba reales, el tiempo de reconocimiento de voz
(faster-whisper) y de extracción de huella (ECAPA) por segmento, en el
perfil activo de config.yaml (sección 8.7 de contexto_sistema_asistencia.md).
Complementa a verificar_entorno.py: ese revisa que todo cargue, este mide
si el retraso que deja es aceptable para el bucle en vivo.

Por defecto prueba solo el modelo de Whisper del perfil activo. Con
`--modelos` se puede probar varios tamaños en la misma tarjeta/CPU y
comparar — útil en la laptop con NVIDIA para elegir entre `medium` y
`large-v3` (sección 8.7), pero cada modelo nuevo se descarga la primera vez,
así que en el equipo de desarrollo (CPU) conviene dejarlo en el valor por
defecto.

Uso:
    python servidor/benchmark_rendimiento.py
    python servidor/benchmark_rendimiento.py --modelos small,medium --limite-s 2.0
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

RAIZ_SERVIDOR = Path(__file__).resolve().parent
RAIZ_PROYECTO = RAIZ_SERVIDOR.parent
for ruta in (RAIZ_PROYECTO / "modelo_asistencia", RAIZ_PROYECTO):
    if str(ruta) not in sys.path:
        sys.path.insert(0, str(ruta))
sys.path.insert(0, str(RAIZ_SERVIDOR))

from config import cargar_config_servidor, resolver_perfil_activo  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# Audios reales ya disponibles en el proyecto (cortos, como lo sería una
# respuesta de un estudiante o un apellido dicho por el profesor).
AUDIOS_DE_PRUEBA = [
    "modelo_asistencia/datos/grabaciones/sesion1/alexandra_corrales/presente_01.wav",
    "modelo_asistencia/datos/grabaciones/sesion1/alexandra_corrales/presente_02.wav",
    "modelo_asistencia/datos/grabaciones/sesion1/alexandra_corrales/nombre_01.wav",
]

LIMITE_S_POR_DEFECTO = 2.0  # un poco menos que VENTANA_PROCESAMIENTO_S de app.py (1.5s) mas margen


def _cargar_audios() -> list[tuple[str, "object", int]]:
    import soundfile as sf

    audios = []
    for ruta_relativa in AUDIOS_DE_PRUEBA:
        ruta = RAIZ_PROYECTO / ruta_relativa
        if not ruta.exists():
            continue
        datos, frecuencia_hz = sf.read(str(ruta), dtype="float32", always_2d=False)
        if datos.ndim > 1:
            datos = datos.mean(axis=1)
        audios.append((ruta.name, datos, frecuencia_hz))
    return audios


def _medir(funcion, repeticiones: int = 3) -> float:
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - inicio)
    return statistics.mean(tiempos)


def benchmark_ecapa(audios: list) -> float:
    from asistencia.motor import MotorDecision

    motor = MotorDecision.cargar(str(RAIZ_PROYECTO / "modelo_asistencia" / "config.yaml"))
    tiempos = [_medir(lambda d=datos, f=frecuencia_hz: motor.extraer_embedding(d, f)) for _, datos, frecuencia_hz in audios]
    return statistics.mean(tiempos) if tiempos else float("nan")


def benchmark_whisper(modelo: str, dispositivo: str, computo: str, idioma: str, audios: list) -> float:
    from servidor.procesamiento.reconocimiento_voz import ReconocedorVoz

    reconocedor = ReconocedorVoz(dispositivo, modelo, computo, idioma)
    tiempos = [
        _medir(lambda d=datos, f=frecuencia_hz: reconocedor.transcribir(d, f)) for _, datos, frecuencia_hz in audios
    ]
    return statistics.mean(tiempos) if tiempos else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelos", default=None, help="Lista separada por comas, ordenada de menor a mayor, p. ej. small,medium,large-v3 (el orden decide cuál se recomienda). Por defecto, solo el del perfil activo.")
    parser.add_argument("--limite-s", type=float, default=LIMITE_S_POR_DEFECTO, help="Retraso máximo aceptable por segmento, en segundos.")
    args = parser.parse_args()

    config = cargar_config_servidor()
    perfil = resolver_perfil_activo(config)
    idioma = config.get("reconocimiento_nombre", {}).get("idioma", "es")

    print("=" * 70)
    print("BENCHMARK DE RENDIMIENTO — SERVIDOR EN VIVO")
    print("=" * 70)
    print(f"Perfil activo: {perfil['nombre']} (dispositivo: {perfil['dispositivo']}, cómputo: {perfil['computo_whisper']})")

    audios = _cargar_audios()
    if not audios:
        print("No se encontraron audios de prueba; no se puede medir nada.")
        sys.exit(1)
    print(f"Audios de prueba: {len(audios)} ({', '.join(a[0] for a in audios)})")

    print("\nMidiendo ECAPA (huella de voz, siempre en el perfil activo)...")
    tiempo_ecapa = benchmark_ecapa(audios)
    print(f"  Promedio por segmento: {tiempo_ecapa:.3f} s")

    modelos = [m.strip() for m in args.modelos.split(",")] if args.modelos else [perfil["modelo_whisper"]]
    resultados: list[tuple[str, float]] = []
    for modelo in modelos:
        print(f"\nMidiendo faster-whisper ('{modelo}', {perfil['dispositivo']}, {perfil['computo_whisper']})...")
        try:
            tiempo_whisper = benchmark_whisper(modelo, perfil["dispositivo"], perfil["computo_whisper"], idioma, audios)
            print(f"  Promedio por segmento: {tiempo_whisper:.3f} s")
            resultados.append((modelo, tiempo_whisper))
        except Exception as error:
            print(f"  No se pudo probar '{modelo}': {error}")

    print("\n" + "=" * 70)
    print(f"Retraso total por segmento = ECAPA + Whisper (límite aceptado: {args.limite_s:.1f} s)")
    dentro_del_limite = [(m, t) for m, t in resultados if tiempo_ecapa + t <= args.limite_s]
    for modelo, tiempo_whisper in resultados:
        total = tiempo_ecapa + tiempo_whisper
        marca = "OK" if total <= args.limite_s else "excede el límite"
        print(f"  {modelo}: {total:.3f} s ({marca})")

    if dentro_del_limite:
        mejor = max(dentro_del_limite, key=lambda par: modelos.index(par[0]))
        print(f"\nRecomendado: '{mejor[0]}' es el modelo más grande probado que queda dentro del límite.")
    else:
        print("\nNinguno de los modelos probados queda dentro del límite; considera un modelo más chico o revisar el límite.")
    print("=" * 70)


if __name__ == "__main__":
    main()
