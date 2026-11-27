"""Carga, recorte de silencio, información e conversión de audio.

El mismo preprocesamiento (cargar_audio + recortar_silencio) se usa siempre:
en entrenamiento, validación, prueba y uso real.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def cargar_audio(ruta: Path, frecuencia_hz: int = 16000) -> np.ndarray:
    """Carga un audio como arreglo float32 mono a la frecuencia pedida."""
    datos, frecuencia_original = sf.read(str(ruta), dtype="float32", always_2d=False)
    if datos.ndim > 1:
        datos = datos.mean(axis=1)
    if frecuencia_original != frecuencia_hz:
        datos = librosa.resample(datos, orig_sr=frecuencia_original, target_sr=frecuencia_hz)
    return datos.astype(np.float32)


def guardar_wav(ruta: Path, datos: np.ndarray, frecuencia_hz: int = 16000) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(ruta), datos.astype(np.float32), frecuencia_hz, subtype="PCM_16")


def recortar_silencio(
    datos: np.ndarray,
    frecuencia_hz: int,
    umbral_silencio_db: float = 35.0,
    margen_s: float = 0.3,
    largo_minimo_s: float = 0.5,
) -> np.ndarray:
    if len(datos) == 0:
        return datos
    pico = float(np.max(np.abs(datos)))
    if pico < 1e-6:
        recortado = datos
    else:
        umbral = pico * (10 ** (-umbral_silencio_db / 20))
        indices = np.flatnonzero(np.abs(datos) > umbral)
        if len(indices) == 0:
            recortado = datos
        else:
            margen_muestras = int(margen_s * frecuencia_hz)
            inicio = max(0, indices[0] - margen_muestras)
            fin = min(len(datos), indices[-1] + margen_muestras + 1)
            recortado = datos[inicio:fin]
    largo_minimo_muestras = int(largo_minimo_s * frecuencia_hz)
    if len(recortado) < largo_minimo_muestras:
        relleno = largo_minimo_muestras - len(recortado)
        antes = relleno // 2
        despues = relleno - antes
        recortado = np.pad(recortado, (antes, despues))
    return recortado


def info_audio(ruta: Path) -> dict:
    """Frecuencia, canales, duración, nivel en dB y proporción de muestras saturadas."""
    datos, frecuencia = sf.read(str(ruta), dtype="float32", always_2d=False)
    canales = 1 if datos.ndim == 1 else datos.shape[1]
    mono = datos if datos.ndim == 1 else datos.mean(axis=1)
    duracion_s = len(mono) / frecuencia if frecuencia else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if len(mono) else 0.0
    nivel_db = 20 * np.log10(rms) if rms > 1e-9 else -120.0
    proporcion_saturada = float(np.mean(np.abs(mono) >= 0.98)) if len(mono) else 0.0
    return {
        "frecuencia_hz": int(frecuencia),
        "canales": canales,
        "duracion_s": duracion_s,
        "nivel_db": nivel_db,
        "proporcion_saturada": proporcion_saturada,
    }


def ffmpeg_disponible() -> bool:
    return shutil.which("ffmpeg") is not None


def convertir_con_ffmpeg(ruta_entrada: Path, ruta_salida: Path, frecuencia_hz: int = 16000) -> None:
    """Convierte cualquier formato soportado por ffmpeg a WAV mono, sin cambiar
    volumen ni aplicar filtros."""
    if not ffmpeg_disponible():
        raise RuntimeError(
            "No se encontró 'ffmpeg' instalado. Instálalo y agrégalo al PATH:\n"
            "  Windows: winget install --id Gyan.FFmpeg\n"
            "  Mac: brew install ffmpeg\n"
            "  Linux: instala el paquete ffmpeg de tu distribución."
        )
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    comando = [
        "ffmpeg", "-y", "-i", str(ruta_entrada),
        "-ac", "1", "-ar", str(frecuencia_hz),
        str(ruta_salida),
    ]
    resultado = subprocess.run(comando, capture_output=True, text=True)
    if resultado.returncode != 0:
        raise RuntimeError(f"ffmpeg no pudo convertir '{ruta_entrada}':\n{resultado.stderr}")
