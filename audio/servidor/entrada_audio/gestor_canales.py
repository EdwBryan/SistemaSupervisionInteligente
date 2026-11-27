"""Acumula el audio que va llegando de cada canal (celulares por WebSocket,
micrófono de la laptop) hasta que el bucle de procesamiento lo recoge.
Thread-safe: los celulares llegan desde el ciclo de eventos de asyncio y la
laptop desde el hilo de audio de sounddevice."""

from __future__ import annotations

import threading
import time

import numpy as np

# Si el procesamiento se atrasa (muchos segmentos detectados, cada uno con
# su propia transcripción de Whisper), el audio sin procesar se sigue
# acumulando y el siguiente ciclo tiene aún más por procesar — un retraso
# que se retroalimenta solo. Para cortar ese ciclo, cada canal guarda como
# máximo esto de audio sin procesar; lo más viejo se descarta en vez de
# intentar procesarlo todo cada vez más tarde.
DURACION_MAXIMA_ACUMULADA_S = 4.0

# Cuando hay al menos un celular conectado y mandando audio, el microfono de
# la laptop se silencia (queda lejos de los alumnos y solo suma ruido).
CANAL_LAPTOP = "laptop"
CELULAR_ACTIVO_S = 3.0


class Canal:
    def __init__(self, nombre: str, frecuencia_hz: int):
        self.nombre = nombre
        self.frecuencia_hz = frecuencia_hz
        self._buffer: list[np.ndarray] = []
        self.ultimo_nivel_rms = 0.0
        self.ultima_actividad = time.time()
        self._lock = threading.Lock()

    def agregar(self, bloque: np.ndarray) -> None:
        if len(bloque) == 0:
            return
        with self._lock:
            self._buffer.append(bloque)
            self.ultima_actividad = time.time()
            self.ultimo_nivel_rms = float(np.sqrt(np.mean(bloque.astype(np.float64) ** 2)))

    def extraer_pendiente(self) -> np.ndarray:
        with self._lock:
            if not self._buffer:
                return np.zeros(0, dtype=np.float32)
            bloque = np.concatenate(self._buffer)
            self._buffer = []
        maximo_muestras = int(DURACION_MAXIMA_ACUMULADA_S * self.frecuencia_hz)
        if len(bloque) > maximo_muestras:
            bloque = bloque[-maximo_muestras:]
        return bloque


class GestorCanales:
    def __init__(self):
        self._canales: dict[str, Canal] = {}
        self._lock = threading.Lock()

    def registrar(self, nombre: str, frecuencia_hz: int) -> Canal:
        canal = Canal(nombre, frecuencia_hz)
        with self._lock:
            self._canales[nombre] = canal
        return canal

    def quitar(self, nombre: str) -> None:
        with self._lock:
            self._canales.pop(nombre, None)

    def nombres_activos(self) -> list[str]:
        with self._lock:
            return list(self._canales.keys())

    def hay_celular_activo(self) -> bool:
        ahora = time.time()
        with self._lock:
            return any(
                nombre != CANAL_LAPTOP and ahora - canal.ultima_actividad < CELULAR_ACTIVO_S
                for nombre, canal in self._canales.items()
            )

    def extraer_todo_pendiente(self, frecuencia_objetivo: int) -> dict[str, np.ndarray]:
        """Para cada canal activo, saca el audio acumulado y lo remuestrea a
        frecuencia_objetivo si llegó a otra frecuencia."""
        import librosa

        resultado: dict[str, np.ndarray] = {}
        silenciar_laptop = self.hay_celular_activo()
        for nombre in self.nombres_activos():
            with self._lock:
                canal = self._canales.get(nombre)
            if canal is None:
                continue
            bloque = canal.extraer_pendiente()
            if silenciar_laptop and nombre == CANAL_LAPTOP:
                continue
            if len(bloque) == 0:
                continue
            if canal.frecuencia_hz != frecuencia_objetivo:
                bloque = librosa.resample(bloque, orig_sr=canal.frecuencia_hz, target_sr=frecuencia_objetivo)
            resultado[nombre] = bloque.astype(np.float32)
        return resultado

    def estado_canales(self) -> list[dict]:
        ahora = time.time()
        silenciar_laptop = self.hay_celular_activo()
        with self._lock:
            return [
                {
                    "canal": canal.nombre,
                    "frecuencia_hz": canal.frecuencia_hz,
                    "nivel_rms": canal.ultimo_nivel_rms,
                    "ultima_actividad_hace_s": round(ahora - canal.ultima_actividad, 2),
                    "tipo": "laptop" if canal.nombre == CANAL_LAPTOP else "celular",
                    "en_uso": not (silenciar_laptop and canal.nombre == CANAL_LAPTOP),
                }
                for canal in self._canales.values()
            ]
