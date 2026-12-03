"""Descarga los modelos de audio una sola vez (con internet). Después todo funciona sin red.

    python -m audio.voz_examen.descargar
"""

import numpy as np

from .config import FS, MODELO_CARA, MODELOS


def main():
    from silero_vad import load_silero_vad
    load_silero_vad()
    print("Silero VAD listo (viene dentro de la librería)")
    from .voces import huella
    huella(np.zeros(FS, dtype=np.float32))
    print(f"ECAPA listo en {MODELOS / 'ecapa'}")
    from .nombres import modelo
    modelo()
    print(f"Whisper listo en {MODELOS / 'whisper'}")
    from .boca import Bocas
    Bocas()
    print(f"Detector de caras listo en {MODELO_CARA}")


if __name__ == "__main__":
    main()
