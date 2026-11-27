"""Función simple para usar el modelo entrenado desde el servidor en vivo
(sección 8.1 de contexto_sistema_asistencia.md): recibe un audio y,
opcionalmente, una lista de estudiantes candidatos, y devuelve decisión,
estudiante, confianza y similitud."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import recortar_silencio
from .clasificador import ModeloAsistencia
from .config import Config, cargar_config
from .embeddings import obtener_extractor


class MotorDecision:
    def __init__(self, config: Config, modelo: ModeloAsistencia):
        self.config = config
        self.modelo = modelo
        self.extractor = obtener_extractor(config, backend=modelo.backend_embeddings)

    @staticmethod
    def cargar(ruta_config: str | None = None, ruta_modelo: str | None = None) -> "MotorDecision":
        config = cargar_config(ruta_config)
        ruta = Path(ruta_modelo) if ruta_modelo else config.ruta("rutas", "salidas") / "modelo.joblib"
        modelo = ModeloAsistencia.cargar(ruta)
        return MotorDecision(config, modelo)

    @property
    def estudiantes_inscritos(self) -> list[str]:
        return [c for c in self.modelo.clases if c != "__desconocido__"]

    def _preprocesar(self, audio: np.ndarray, frecuencia_hz: int) -> np.ndarray:
        esperada = self.config.get("audio", "frecuencia_hz", default=16000)
        if frecuencia_hz != esperada:
            raise ValueError(f"El audio debe estar a {esperada} Hz (llegó a {frecuencia_hz} Hz).")
        if self.config.get("audio", "recortar_silencio", default=True):
            audio = recortar_silencio(
                audio,
                frecuencia_hz,
                umbral_silencio_db=self.config.get("audio", "umbral_silencio_db", default=35),
                margen_s=self.config.get("audio", "margen_s", default=0.3),
                largo_minimo_s=self.config.get("audio", "largo_minimo_s", default=0.5),
            )
        return audio

    def extraer_embedding(self, audio: np.ndarray, frecuencia_hz: int) -> np.ndarray:
        return self.extractor.extraer(self._preprocesar(audio, frecuencia_hz))

    def decidir_vector(self, vector: np.ndarray, candidatos: list[str] | None = None) -> dict:
        resultado = self.modelo.decidir(vector, candidatos)
        resultado["mejores_opciones"] = self.modelo.mejores_clases(vector, n=3)
        return resultado

    def decidir_audio(self, audio: np.ndarray, frecuencia_hz: int, candidatos: list[str] | None = None) -> dict:
        vector = self.extraer_embedding(audio, frecuencia_hz)
        return self.decidir_vector(vector, candidatos)
