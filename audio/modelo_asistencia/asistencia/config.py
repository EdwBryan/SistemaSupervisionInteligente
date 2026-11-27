"""Carga de config.yaml (y config.local.yaml, si existe) y resolución de rutas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent


def _combinar(base: dict, extra: dict) -> dict:
    resultado = dict(base)
    for clave, valor in extra.items():
        if isinstance(valor, dict) and isinstance(resultado.get(clave), dict):
            resultado[clave] = _combinar(resultado[clave], valor)
        else:
            resultado[clave] = valor
    return resultado


class Config:
    def __init__(self, datos: dict, raiz: Path):
        self._datos = datos
        self.raiz = raiz

    def get(self, *claves: str, default: Any = None) -> Any:
        actual: Any = self._datos
        for clave in claves:
            if not isinstance(actual, dict) or clave not in actual:
                return default
            actual = actual[clave]
        return actual

    def ruta(self, *claves: str) -> Path:
        valor = self.get(*claves)
        if valor is None:
            raise KeyError(f"No existe la ruta de configuración: {claves}")
        return (self.raiz / valor).resolve()


def cargar_config(ruta_config: str | None = None) -> Config:
    ruta = Path(ruta_config).resolve() if ruta_config else RAIZ_PROYECTO / "config.yaml"
    with open(ruta, "r", encoding="utf-8") as f:
        datos = yaml.safe_load(f) or {}
    ruta_local = ruta.parent / "config.local.yaml"
    if ruta_local.exists():
        with open(ruta_local, "r", encoding="utf-8") as f:
            datos = _combinar(datos, yaml.safe_load(f) or {})
    return Config(datos, ruta.parent)
