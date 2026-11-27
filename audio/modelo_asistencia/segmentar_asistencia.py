#!/usr/bin/env python3
"""Corta una grabación larga de la asistencia en segmentos de voz y genera la
plantilla de etiquetado. Acepta los formatos habituales de un celular
(.m4a, .mp3, .aac, .ogg, .opus, .amr y .wav).

Uso:
    python segmentar_asistencia.py datos/prueba_aula/asistencia.m4a
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asistencia.audio import cargar_audio, convertir_con_ffmpeg, ffmpeg_disponible, guardar_wav
from asistencia.config import cargar_config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

FORMATOS_CELULAR = {".m4a", ".mp3", ".aac", ".ogg", ".opus", ".amr"}
DURACION_MINIMA_S = 0.25
UNION_PAUSAS_S = 0.3
DURACION_MAXIMA_S = 8.0


def detectar_segmentos(audio: np.ndarray, frecuencia_hz: int, umbral_silencio_db: float = 35.0) -> list[tuple[float, float]]:
    pico = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if pico < 1e-6:
        return []
    umbral = pico * (10 ** (-umbral_silencio_db / 20))

    tamano_ventana = max(1, int(0.02 * frecuencia_hz))
    energia = np.array(
        [np.sqrt(np.mean(audio[i : i + tamano_ventana] ** 2)) for i in range(0, len(audio), tamano_ventana)]
    )
    con_voz = energia > umbral

    segmentos = []
    inicio = None
    for i, activo in enumerate(con_voz):
        t = i * tamano_ventana / frecuencia_hz
        if activo and inicio is None:
            inicio = t
        elif not activo and inicio is not None:
            segmentos.append((inicio, t))
            inicio = None
    if inicio is not None:
        segmentos.append((inicio, len(audio) / frecuencia_hz))

    unidos = []
    for inicio, fin in segmentos:
        if unidos and inicio - unidos[-1][1] <= UNION_PAUSAS_S:
            unidos[-1] = (unidos[-1][0], fin)
        else:
            unidos.append((inicio, fin))

    return [
        (inicio, fin)
        for inicio, fin in unidos
        if DURACION_MINIMA_S <= (fin - inicio) <= DURACION_MAXIMA_S
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Grabación continua de la asistencia.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--salida", default=None, help="Carpeta de salida (por defecto, junto al audio).")
    args = parser.parse_args()

    config = cargar_config(args.config)
    frecuencia_hz = config.get("audio", "frecuencia_hz", default=16000)
    ruta_audio = Path(args.audio)
    if not ruta_audio.exists():
        print(f"No existe el archivo {ruta_audio}.")
        sys.exit(1)

    carpeta_salida = Path(args.salida) if args.salida else ruta_audio.parent / f"{ruta_audio.stem}_segmentos"
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    ruta_wav = ruta_audio
    if ruta_audio.suffix.lower() in FORMATOS_CELULAR:
        if not ffmpeg_disponible():
            print(
                "No se encontró 'ffmpeg', necesario para convertir este formato. Instálalo:\n"
                "  Windows: winget install --id Gyan.FFmpeg\n"
                "  Mac: brew install ffmpeg\n"
                "  Linux: instala el paquete ffmpeg de tu distribución."
            )
            sys.exit(1)
        ruta_wav = carpeta_salida / f"{ruta_audio.stem}_convertido.wav"
        print(f"Convirtiendo {ruta_audio} a WAV de {frecuencia_hz} Hz, mono...")
        convertir_con_ffmpeg(ruta_audio, ruta_wav, frecuencia_hz)
    elif ruta_audio.suffix.lower() != ".wav":
        print(f"Formato no reconocido: {ruta_audio.suffix}")
        sys.exit(1)

    audio = cargar_audio(ruta_wav, frecuencia_hz)
    print("Detectando segmentos de voz...")
    segmentos = detectar_segmentos(audio, frecuencia_hz, config.get("audio", "umbral_silencio_db", default=35))
    print(f"Se encontraron {len(segmentos)} segmentos.")

    filas = []
    for i, (inicio, fin) in enumerate(segmentos, start=1):
        nombre_archivo = f"segmento_{i:04d}.wav"
        inicio_muestra = int(inicio * frecuencia_hz)
        fin_muestra = int(fin * frecuencia_hz)
        guardar_wav(carpeta_salida / nombre_archivo, audio[inicio_muestra:fin_muestra], frecuencia_hz)
        filas.append(
            {
                "archivo": nombre_archivo,
                "inicio_s": round(inicio, 3),
                "fin_s": round(fin, 3),
                "estudiante_verdad": "",
                "llamado": "",
                "zona": "",
            }
        )

    ruta_plantilla = carpeta_salida / "verdad_plantilla.csv"
    pd.DataFrame(filas).to_csv(ruta_plantilla, index=False, encoding="utf-8")

    print(f"\nSegmentos guardados en: {carpeta_salida}")
    print(f"Plantilla para completar a mano: {ruta_plantilla}")
    print(
        "Completa 'estudiante_verdad' (identificador, 'ninguno', 'profesor' o 'ignorar'), "
        "'llamado' (uno o varios identificadores separados por ';') y 'zona' antes de usar evaluar.py."
    )


if __name__ == "__main__":
    main()
