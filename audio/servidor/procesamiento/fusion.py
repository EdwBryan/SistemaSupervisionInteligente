"""Fusión de canales (sección 8.4, paso 5, de contexto_sistema_asistencia.md).

Versión inicial: se descartan los canales con voz débil y se combina el
embedding de los demás ponderando por la calidad estimada de cada canal
(relación señal-ruido aproximada). La decisión final se toma una sola vez,
sobre el embedding ya fusionado, con la misma regla de modelo_asistencia
(sección 9 de modelo_asistencia_voz.md) — así no hay dos reglas de decisión
distintas en el proyecto.
"""

from __future__ import annotations

import numpy as np

from .segmentacion import SegmentoDetectado

TOLERANCIA_SOLAPAMIENTO_S = 0.5
CALIDAD_MINIMA = 1.5


def calidad_relativa(audio: np.ndarray) -> float:
    """Relación entre el pico y el nivel RMS; una aproximación simple de SNR."""
    if len(audio) == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(audio**2)))
    pico = float(np.max(np.abs(audio)))
    return pico / (rms + 1e-9)


def agrupar_por_solapamiento(
    segmentos: list[SegmentoDetectado], tolerancia_s: float = TOLERANCIA_SOLAPAMIENTO_S
) -> list[list[SegmentoDetectado]]:
    """Agrupa segmentos de distintos canales cuyos intervalos de tiempo se
    solapan (con cierta tolerancia): se asume que son el mismo evento."""
    ordenados = sorted(segmentos, key=lambda s: s.inicio_s)
    grupos: list[list[SegmentoDetectado]] = []
    for segmento in ordenados:
        ubicado = False
        for grupo in grupos:
            inicio_grupo = min(s.inicio_s for s in grupo)
            fin_grupo = max(s.fin_s for s in grupo)
            if segmento.inicio_s <= fin_grupo + tolerancia_s and segmento.fin_s >= inicio_grupo - tolerancia_s:
                grupo.append(segmento)
                ubicado = True
                break
        if not ubicado:
            grupos.append([segmento])
    return grupos


def elegir_canales(grupo: list[SegmentoDetectado], calidad_minima: float = CALIDAD_MINIMA) -> list[SegmentoDetectado]:
    """Descarta canales con voz débil; si ninguno pasa el umbral, usa el mejor disponible
    (para no perder el evento solo porque todos los canales son mediocres)."""
    calidades = [(s, calidad_relativa(s.audio)) for s in grupo]
    buenos = [s for s, c in calidades if c >= calidad_minima]
    if buenos:
        return buenos
    mejor = max(calidades, key=lambda par: par[1])[0]
    return [mejor]


def fusionar_embeddings(vectores_con_calidad: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Promedio ponderado de los embeddings de varios canales, pesando por la
    calidad (SNR aproximado) de cada canal."""
    vectores = np.stack([v for v, _ in vectores_con_calidad])
    pesos = np.array([max(c, 1e-6) for _, c in vectores_con_calidad])
    return np.average(vectores, axis=0, weights=pesos)
