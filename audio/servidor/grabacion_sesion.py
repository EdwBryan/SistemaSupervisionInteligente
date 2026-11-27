"""Modo de grabación de sesión (sección 12 de contexto_sistema_asistencia.md):
para la prueba final en el aula (Fase 7), guarda el audio de cada canal y el
registro de eventos del bus, solo en esta laptop, para evaluar después sin
usarlo para entrenar ni para calibrar (eso ya se hizo con la sesión 1 en la
Fase 1). Desactivado por defecto: se activa a propósito, con el aviso
correspondiente al grupo (sección 12, última línea), con la variable de
entorno GRABAR_SESION=1."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf


class GrabadorSesion:
    def __init__(self, carpeta_base: Path, frecuencia_hz: int):
        marca = time.strftime("%Y%m%d_%H%M%S")
        self.carpeta = carpeta_base / marca
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self.frecuencia_hz = frecuencia_hz
        self._archivos: dict[str, sf.SoundFile] = {}
        self._archivo_eventos = open(self.carpeta / "eventos.jsonl", "a", encoding="utf-8")

    def agregar_audio(self, canal: str, bloque: np.ndarray) -> None:
        """Guarda el audio ya remuestreado a la frecuencia común (el mismo
        que recibe procesar_ventana), uno por canal, de forma continua."""
        if len(bloque) == 0:
            return
        archivo = self._archivos.get(canal)
        if archivo is None:
            archivo = sf.SoundFile(
                str(self.carpeta / f"{canal}.wav"), mode="w", samplerate=self.frecuencia_hz, channels=1, subtype="PCM_16"
            )
            self._archivos[canal] = archivo
        archivo.write(bloque)

    def registrar_evento(self, evento: dict) -> None:
        """Guarda cada evento del bus (audio.llamado, audio.asistencia) con
        la hora en la que se guardó, para poder reconstruir después qué pasó
        y cuándo (sección 12: retraso, aciertos por zona, etc.)."""
        linea = {"t_guardado": int(time.time() * 1000), **evento}
        self._archivo_eventos.write(json.dumps(linea, ensure_ascii=False) + "\n")
        self._archivo_eventos.flush()

    def cerrar(self) -> None:
        for archivo in self._archivos.values():
            archivo.close()
        self._archivo_eventos.close()
