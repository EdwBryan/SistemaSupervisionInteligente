#!/usr/bin/env python3
"""Muestra si faster-whisper puede cargar un modelo en el dispositivo del
perfil activo, si rapidfuzz y sounddevice están disponibles, y termina con
una lista de problemas y cómo resolverlos (sección 8.7 de
contexto_sistema_asistencia.md). Complementa a
../modelo_asistencia/verificar_entorno.py (ese revisa lo que usa el
entrenamiento; este revisa lo que usa el servidor en vivo).

Uso:
    python verificar_entorno.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import cargar_config_servidor, resolver_perfil_activo  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def main() -> None:
    problemas: list[str] = []

    print("=" * 60)
    print("VERIFICACIÓN DEL ENTORNO — SERVIDOR EN VIVO")
    print("=" * 60)

    config = cargar_config_servidor()
    perfil = resolver_perfil_activo(config)
    print(f"Perfil activo: {perfil['nombre']} (dispositivo: {perfil['dispositivo']}, modelo whisper: {perfil['modelo_whisper']})")

    for paquete in ("rapidfuzz", "sounddevice", "cryptography", "qrcode", "websockets"):
        try:
            __import__(paquete)
            print(f"{paquete}: disponible")
        except ImportError:
            problemas.append(f"Falta '{paquete}'. Instala con: pip install -r requirements.txt")

    try:
        from faster_whisper import WhisperModel

        print(f"Cargando faster-whisper ('{perfil['modelo_whisper']}', {perfil['dispositivo']}, {perfil['computo_whisper']})...")
        inicio = time.time()
        modelo = WhisperModel(perfil["modelo_whisper"], device=perfil["dispositivo"], compute_type=perfil["computo_whisper"])
        print(f"  Cargado en {time.time() - inicio:.1f} s.")
        del modelo
    except ImportError:
        problemas.append("Falta 'faster-whisper'. Instala con: pip install -r requirements.txt")
    except Exception as error:  # dispositivo/compute_type inválido, CUDA sin cuDNN, etc.
        problemas.append(
            f"No se pudo cargar faster-whisper con el perfil '{perfil['nombre']}': {error}\n"
            "    Revisa la sección 8.7 de contexto_sistema_asistencia.md (CUDA 12 + cuBLAS + cuDNN 9 en el PATH)."
        )

    try:
        import sounddevice as sd

        sd.query_devices(kind="input")
        print("Micrófono de entrada: disponible")
    except Exception:
        print("Micrófono de entrada: no se encontró ninguno (el canal 'laptop' quedará desactivado).")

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
