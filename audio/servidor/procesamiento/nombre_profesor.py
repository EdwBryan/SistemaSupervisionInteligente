"""Resuelve el apellido que dice el profesor contra la lista oficial del
salón, con similitud aproximada de texto (sección 8.4, paso 3, de
contexto_sistema_asistencia.md). El profesor llama solo por apellido y hay
apellidos repetidos, así que el resultado es un CONJUNTO de candidatos: la
voz decide entre ellos más adelante (eso ya lo hace el modelo, sección 9 de
modelo_asistencia_voz.md)."""

from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz

from .reconocimiento_voz import normalizar_texto


MAXIMO_PALABRAS_LLAMADO = 4


def resolver_candidatos_por_apellido(
    texto_transcrito: str, estudiantes: pd.DataFrame, umbral: float = 80.0
) -> tuple[list[str], float, bool]:
    """Devuelve (candidatos, mejor_puntaje, entendido). `entendido` es
    False cuando ningún apellido de la lista superó el umbral — el panel
    debe mostrar "llamado no entendido" en ese caso (las respuestas
    siguientes se procesan sin pista)."""
    texto_normalizado = normalizar_texto(texto_transcrito)
    if not texto_normalizado or estudiantes.empty:
        return [], 0.0, False

    palabras = texto_normalizado.split()
    if len(palabras) > MAXIMO_PALABRAS_LLAMADO:
        # Un profesor real llama solo por apellido (como mucho nombre +
        # apellido): una frase larga no es un llamado, aunque alguna de sus
        # palabras coincida por casualidad con un apellido real (confirmado
        # en pruebas reales: una oración inventada por Whisper contenía la
        # palabra "vigo", que coincide con el apellido "Vigo").
        return [], 0.0, False
    mejor_puntaje_global = 0.0
    coincidencias: dict[str, float] = {}

    for _, fila in estudiantes.iterrows():
        apellido1 = normalizar_texto(str(fila.get("apellido1", "")))
        apellido2 = normalizar_texto(str(fila.get("apellido2", "")))
        puntaje = max(
            [fuzz.ratio(palabra, apellido) for palabra in palabras for apellido in (apellido1, apellido2) if apellido]
            + [fuzz.partial_ratio(texto_normalizado, apellido) for apellido in (apellido1, apellido2) if apellido]
            + [0.0]
        )
        if puntaje >= umbral:
            coincidencias[fila["id"]] = puntaje
            mejor_puntaje_global = max(mejor_puntaje_global, puntaje)

    if not coincidencias:
        return [], 0.0, False
    return list(coincidencias.keys()), mejor_puntaje_global, True
