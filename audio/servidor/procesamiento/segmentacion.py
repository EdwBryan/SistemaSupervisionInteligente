"""Detección de voz y segmentación por canal (sección 8.4, paso 1, de
contexto_sistema_asistencia.md). Misma idea que modelo_asistencia/segmentar_asistencia.py,
generalizada para usarse por canal en el procesamiento en vivo o en el simulador."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DURACION_MINIMA_S = 0.25
UNION_PAUSAS_S = 0.3
DURACION_MAXIMA_S = 8.0


@dataclass
class SegmentoDetectado:
    canal: str
    inicio_s: float
    fin_s: float
    audio: np.ndarray


def detectar_segmentos(
    audio: np.ndarray,
    frecuencia_hz: int,
    umbral_silencio_db: float = 35.0,
    duracion_minima_s: float = DURACION_MINIMA_S,
    union_pausas_s: float = UNION_PAUSAS_S,
    duracion_maxima_s: float = DURACION_MAXIMA_S,
) -> list[tuple[float, float]]:
    """Devuelve una lista de (inicio_s, fin_s) con los tramos donde hay voz."""
    pico = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if pico < 1e-6:
        return []
    umbral = pico * (10 ** (-umbral_silencio_db / 20))

    tamano_ventana = max(1, int(0.02 * frecuencia_hz))
    energia = np.array(
        [np.sqrt(np.mean(audio[i : i + tamano_ventana] ** 2)) for i in range(0, len(audio), tamano_ventana)]
    )
    con_voz = energia > umbral

    segmentos = []
    inicio = None
    for i, activo in enumerate(con_voz):
        t = i * tamano_ventana / frecuencia_hz
        if activo and inicio is None:
            inicio = t
        elif not activo and inicio is not None:
            segmentos.append((inicio, t))
            inicio = None
    if inicio is not None:
        segmentos.append((inicio, len(audio) / frecuencia_hz))

    unidos: list[tuple[float, float]] = []
    for inicio, fin in segmentos:
        if unidos and inicio - unidos[-1][1] <= union_pausas_s:
            unidos[-1] = (unidos[-1][0], fin)
        else:
            unidos.append((inicio, fin))

    return [(i, f) for i, f in unidos if duracion_minima_s <= (f - i) <= duracion_maxima_s]


def segmentar_canal(canal: str, audio: np.ndarray, frecuencia_hz: int, umbral_silencio_db: float = 35.0) -> list[SegmentoDetectado]:
    tramos = detectar_segmentos(audio, frecuencia_hz, umbral_silencio_db)
    resultado = []
    for inicio_s, fin_s in tramos:
        inicio_muestra = int(inicio_s * frecuencia_hz)
        fin_muestra = int(fin_s * frecuencia_hz)
        resultado.append(SegmentoDetectado(canal, inicio_s, fin_s, audio[inicio_muestra:fin_muestra]))
    return resultado
