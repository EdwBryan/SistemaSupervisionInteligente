"""Aumento de datos. Se aplica únicamente al conjunto de entrenamiento: nunca
a validación, a la sesión 2 ni a la toma del aula."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt


def cambiar_volumen(datos: np.ndarray, rng: np.random.Generator, rango_db=(-10, 6)) -> np.ndarray:
    ganancia_db = rng.uniform(*rango_db)
    factor = 10 ** (ganancia_db / 20)
    return np.clip(datos * factor, -1.0, 1.0).astype(np.float32)


def reverberacion(
    datos: np.ndarray, frecuencia_hz: int, rng: np.random.Generator, rango_rt60=(0.2, 0.8)
) -> np.ndarray:
    rt60 = rng.uniform(*rango_rt60)
    largo = max(2, int(rt60 * frecuencia_hz))
    decaimiento = np.exp(-np.linspace(0, 6, largo))
    respuesta = rng.standard_normal(largo).astype(np.float32) * decaimiento
    respuesta /= np.sum(np.abs(respuesta)) + 1e-9
    salida = np.convolve(datos, respuesta, mode="full")[: len(datos)]
    pico = np.max(np.abs(salida)) if len(salida) else 0.0
    if pico > 1.0:
        salida = salida / pico
    return salida.astype(np.float32)


def filtro_dispositivo(datos: np.ndarray, frecuencia_hz: int, rng: np.random.Generator) -> np.ndarray:
    corte_bajo = rng.uniform(50, 300)
    corte_alto = rng.uniform(3000, max(3100, frecuencia_hz / 2 - 100))
    sos = butter(4, [corte_bajo, corte_alto], btype="bandpass", fs=frecuencia_hz, output="sos")
    return sosfilt(sos, datos).astype(np.float32)


def ruido_fondo(
    datos: np.ndarray, rng: np.random.Generator, snr_db=(5, 25), fragmentos_ruido: list[np.ndarray] | None = None
) -> np.ndarray:
    snr = rng.uniform(*snr_db)
    potencia_senal = float(np.mean(datos**2)) + 1e-12
    if fragmentos_ruido:
        base = fragmentos_ruido[rng.integers(0, len(fragmentos_ruido))]
        ruido = _ajustar_largo(base, len(datos), rng)
    elif rng.random() < 0.5:
        ruido = rng.standard_normal(len(datos)).astype(np.float32)
    else:
        blanco = rng.standard_normal(len(datos) + 1).astype(np.float32)
        ruido = np.cumsum(blanco)[: len(datos)]
        pico = np.max(np.abs(ruido))
        ruido = ruido / pico if pico > 1e-9 else ruido
    potencia_ruido = float(np.mean(ruido**2)) + 1e-12
    factor = np.sqrt(potencia_senal / (10 ** (snr / 10)) / potencia_ruido)
    mezcla = datos + ruido * factor
    pico = np.max(np.abs(mezcla)) if len(mezcla) else 0.0
    if pico > 1.0:
        mezcla = mezcla / pico
    return mezcla.astype(np.float32)


def voces_fondo(
    datos: np.ndarray,
    voces_otros: list[np.ndarray],
    rng: np.random.Generator,
    snr_db=(5, 20),
    cantidad=(2, 4),
) -> np.ndarray:
    """Mezcla entre `cantidad` voces de OTROS estudiantes a bajo volumen.
    Nunca se mezcla la voz del propio estudiante (eso se garantiza afuera,
    al construir la lista `voces_otros`)."""
    if not voces_otros:
        return datos
    n = int(rng.integers(cantidad[0], cantidad[1] + 1))
    indices = rng.integers(0, len(voces_otros), size=min(n, len(voces_otros)))
    salida = datos.copy()
    potencia_senal = float(np.mean(datos**2)) + 1e-12
    for i in indices:
        fragmento = _ajustar_largo(voces_otros[i], len(datos), rng)
        snr = rng.uniform(*snr_db)
        potencia_fragmento = float(np.mean(fragmento**2)) + 1e-12
        factor = np.sqrt(potencia_senal / (10 ** (snr / 10)) / potencia_fragmento)
        salida = salida + fragmento * factor
    pico = np.max(np.abs(salida)) if len(salida) else 0.0
    if pico > 1.0:
        salida = salida / pico
    return salida.astype(np.float32)


def _ajustar_largo(audio: np.ndarray, largo: int, rng: np.random.Generator) -> np.ndarray:
    if len(audio) == 0:
        return np.zeros(largo, dtype=np.float32)
    if len(audio) < largo:
        repeticiones = int(np.ceil(largo / len(audio)))
        audio = np.tile(audio, repeticiones)
    inicio = int(rng.integers(0, max(1, len(audio) - largo + 1)))
    return audio[inicio : inicio + largo]


def aplicar_aumento_aleatorio(
    datos: np.ndarray,
    frecuencia_hz: int,
    config,
    rng: np.random.Generator,
    voces_otros: list[np.ndarray] | None = None,
    fragmentos_ruido: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Combina transformaciones al azar según las probabilidades de config.yaml."""
    salida = cambiar_volumen(datos, rng, tuple(config.get("aumento", "ganancia_db", default=[-10, 6])))

    if rng.random() < config.get("aumento", "prob_reverberacion", default=0.5):
        salida = reverberacion(
            salida, frecuencia_hz, rng, tuple(config.get("aumento", "rt60_s", default=[0.2, 0.8]))
        )

    if rng.random() < config.get("aumento", "prob_filtro_dispositivo", default=0.5):
        salida = filtro_dispositivo(salida, frecuencia_hz, rng)

    if rng.random() < config.get("aumento", "prob_ruido", default=0.8):
        salida = ruido_fondo(
            salida, rng, tuple(config.get("aumento", "snr_ruido_db", default=[5, 25])), fragmentos_ruido
        )

    if voces_otros and rng.random() < config.get("aumento", "prob_voces_fondo", default=0.5):
        salida = voces_fondo(
            salida,
            voces_otros,
            rng,
            tuple(config.get("aumento", "snr_voces_db", default=[5, 20])),
            tuple(config.get("aumento", "voces_fondo", default=[2, 4])),
        )

    pico = np.max(np.abs(salida)) if len(salida) else 0.0
    if pico > 1.0:
        salida = salida / pico
    return salida.astype(np.float32)
