"""Extractores de huella de voz. Ambos reciben un audio (arreglo float32 a
16 kHz) y devuelven un vector; misma interfaz para poder intercambiarlos."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ExtractorMFCC:
    """Solo para probar el flujo sin descargar el modelo base. No se usa para
    resultados reales."""

    nombre = "mfcc"

    def __init__(self, frecuencia_hz: int = 16000):
        self.frecuencia_hz = frecuencia_hz

    def extraer(self, datos: np.ndarray) -> np.ndarray:
        import librosa

        if len(datos) < 512:
            datos = np.pad(datos, (0, 512 - len(datos)))
        mfcc = librosa.feature.mfcc(y=datos, sr=self.frecuencia_hz, n_mfcc=13)
        delta = librosa.feature.delta(mfcc)
        vector = np.concatenate(
            [mfcc.mean(axis=1), mfcc.std(axis=1), delta.mean(axis=1), delta.std(axis=1)]
        )
        return vector.astype(np.float32)


class ExtractorEcapa:
    """ECAPA-TDNN preentrenado de SpeechBrain (speechbrain/spkrec-ecapa-voxceleb),
    192 dimensiones. Descarga el modelo base la primera vez."""

    nombre = "ecapa"

    def __init__(self, carpeta_modelos_base: Path, dispositivo: str = "cpu"):
        self.dispositivo = dispositivo
        self._carpeta = carpeta_modelos_base
        self._modelo = None

    def _cargar(self) -> None:
        if self._modelo is not None:
            return
        carpeta_destino = self._carpeta / "spkrec-ecapa-voxceleb"
        carpeta_destino.mkdir(parents=True, exist_ok=True)
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier  # versiones antiguas
        try:
            from speechbrain.utils.fetching import LocalStrategy

            estrategia_local = LocalStrategy.COPY  # SYMLINK falla en Windows sin modo desarrollador
        except ImportError:
            estrategia_local = None

        argumentos = dict(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(carpeta_destino),
            run_opts={"device": self.dispositivo},
        )
        if estrategia_local is not None:
            argumentos["local_strategy"] = estrategia_local
        self._modelo = EncoderClassifier.from_hparams(**argumentos)

    def extraer(self, datos: np.ndarray) -> np.ndarray:
        import torch

        self._cargar()
        with torch.no_grad():
            tensor = torch.from_numpy(datos).float().unsqueeze(0)
            vector = self._modelo.encode_batch(tensor)
        return vector.squeeze().cpu().numpy().astype(np.float32)


def resolver_dispositivo(preferido: str = "auto") -> str:
    if preferido == "cpu":
        return "cpu"
    try:
        import torch

        if preferido in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    if preferido == "cuda":
        print("Aviso: se pidió 'cuda' pero no hay tarjeta gráfica disponible; se usa 'cpu'.")
    return "cpu"


def obtener_extractor(config, backend: str | None = None):
    backend = backend or config.get("embeddings", "backend", default="ecapa")
    frecuencia_hz = config.get("audio", "frecuencia_hz", default=16000)
    if backend == "mfcc":
        return ExtractorMFCC(frecuencia_hz)
    if backend == "ecapa":
        dispositivo = resolver_dispositivo(config.get("embeddings", "dispositivo", default="auto"))
        carpeta_modelos_base = config.ruta("rutas", "salidas") / "modelos_base"
        return ExtractorEcapa(carpeta_modelos_base, dispositivo)
    raise ValueError(f"Extractor de embeddings desconocido: '{backend}' (usa 'ecapa' o 'mfcc')")
