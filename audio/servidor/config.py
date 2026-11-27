"""Carga config.yaml del servidor y resuelve el perfil de dispositivo activo
(sección 8.7 de contexto_sistema_asistencia.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

RAIZ_SERVIDOR = Path(__file__).resolve().parent


def cargar_config_servidor(ruta: str | None = None) -> dict[str, Any]:
    ruta_resuelta = Path(ruta) if ruta else RAIZ_SERVIDOR / "config.yaml"
    with open(ruta_resuelta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolver_perfil_activo(config: dict[str, Any]) -> dict[str, Any]:
    """Si el perfil es 'auto', detecta si hay tarjeta gráfica y usa
    'laptop_gpu' o 'desarrollo' según corresponda."""
    nombre_perfil = config.get("perfil", "auto")
    perfiles = config.get("perfiles", {})

    if nombre_perfil == "auto":
        try:
            import torch

            nombre_perfil = "laptop_gpu" if torch.cuda.is_available() else "desarrollo"
        except ImportError:
            nombre_perfil = "desarrollo"

    perfil = perfiles.get(nombre_perfil, perfiles.get("desarrollo", {"dispositivo": "cpu", "modelo_whisper": "small", "computo_whisper": "int8"}))
    return {"nombre": nombre_perfil, **perfil}
