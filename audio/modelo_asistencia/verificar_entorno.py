#!/usr/bin/env python3
"""Muestra versiones de Python y bibliotecas, si `torch` ve la tarjeta
gráfica, si `ffmpeg` está disponible y el perfil de ejecución elegido.
Termina con una lista de problemas y cómo resolverlos (sección 8.7 de
contexto_sistema_asistencia.md).

Uso:
    python verificar_entorno.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asistencia.audio import ffmpeg_disponible
from asistencia.config import cargar_config
from asistencia.embeddings import resolver_dispositivo

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def main() -> None:
    problemas: list[str] = []

    print("=" * 60)
    print("VERIFICACIÓN DEL ENTORNO")
    print("=" * 60)
    print(f"Python: {sys.version.split()[0]}")

    try:
        config = cargar_config()
        perfil = config.get("embeddings", "dispositivo", default="auto")
    except FileNotFoundError:
        print("Aviso: no se encontró config.yaml en la carpeta del proyecto.")
        perfil = "auto"

    try:
        import numpy

        print(f"numpy: {numpy.__version__}")
    except ImportError:
        problemas.append("Falta 'numpy'. Instala con: pip install -r requirements.txt")

    for paquete in ("scipy", "sklearn", "pandas", "soundfile", "librosa", "joblib", "yaml", "tqdm"):
        try:
            modulo = __import__(paquete)
            version = getattr(modulo, "__version__", "sin versión")
            print(f"{paquete}: {version}")
        except ImportError:
            problemas.append(f"Falta '{paquete}'. Instala con: pip install -r requirements.txt")

    dispositivo_torch = "cpu"
    try:
        import torch

        print(f"torch: {torch.__version__}")
        hay_cuda = torch.cuda.is_available()
        print(f"¿torch ve una tarjeta gráfica (CUDA)?: {'sí' if hay_cuda else 'no'}")
        if hay_cuda:
            print(f"  Tarjeta: {torch.cuda.get_device_name(0)}")
        dispositivo_torch = resolver_dispositivo(perfil)
        print(f"Dispositivo que se usará para los embeddings (perfil '{perfil}'): {dispositivo_torch}")
    except ImportError:
        problemas.append("Falta 'torch'. Instala con: pip install -r requirements.txt")

    try:
        import speechbrain

        print(f"speechbrain: {getattr(speechbrain, '__version__', 'sin versión')}")
    except ImportError:
        problemas.append(
            "Falta 'speechbrain' (necesario para el extractor 'ecapa'). "
            "Instala con: pip install -r requirements.txt. Mientras tanto, puedes "
            "probar el flujo con --backend mfcc."
        )

    if ffmpeg_disponible():
        print("ffmpeg: disponible (necesario para segmentar_asistencia.py)")
    else:
        problemas.append(
            "Falta 'ffmpeg' (necesario para convertir grabaciones de celular en "
            "segmentar_asistencia.py). Instálalo:\n"
            "    Windows: winget install --id Gyan.FFmpeg\n"
            "    Mac: brew install ffmpeg\n"
            "    Linux: instala el paquete ffmpeg de tu distribución."
        )

    try:
        import faster_whisper  # noqa: F401

        print("faster-whisper: disponible")
    except ImportError:
        print(
            "faster-whisper: no instalado (no es necesario en esta fase; se usa a partir "
            "de la Fase 5, para el reconocimiento del apellido del profesor)."
        )

    print("\n" + "=" * 60)
    if problemas:
        print(f"PROBLEMAS ENCONTRADOS ({len(problemas)}):")
        for problema in problemas:
            print(f"  - {problema}")
    else:
        print("No se encontraron problemas. El entorno está listo.")
    print("=" * 60)

    sys.exit(1 if problemas else 0)


if __name__ == "__main__":
    main()
