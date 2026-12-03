"""Módulo de audio del Sistema de Supervisión: micrófono del dispositivo, asistencia por voz,
transcripción, participación y alertas que cruzan la voz con lo que ve la cámara."""

import threading

from .supervisor import SupervisorAudio

__all__ = ["SupervisorAudio", "precargar"]


def precargar(esperar=False):
    """Carga ECAPA y Whisper en segundo plano (como el precalentado de YOLO), para que la
    primera voz no espere a los modelos. Si falla, el supervisor lo reintenta y lo avisa."""

    from .config import APAGADO
    if APAGADO:
        return

    def cargar():
        try:
            import numpy as np
            from .config import FS
            from .nombres import transcribir
            from .voces import huella
            huella(np.zeros(FS, dtype=np.float32))
            transcribir(np.zeros(FS, dtype=np.float32), [])
        except Exception:
            pass

    hilo = threading.Thread(target=cargar, daemon=True)
    hilo.start()
    if esperar:
        hilo.join()
