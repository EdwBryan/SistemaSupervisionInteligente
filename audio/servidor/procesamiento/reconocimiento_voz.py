"""Reconocimiento de voz a texto con faster-whisper: se usa para el apellido
del profesor y para verificar que la respuesta del estudiante sea válida
(sección 8.4, pasos 3 y 4, de contexto_sistema_asistencia.md).

El dispositivo no se fija en el código: se elige con el perfil activo
(sección 8.7). Si se pide 'cuda' y no hay tarjeta, se cae a 'cpu' con un
aviso en español, sin detenerse."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from rapidfuzz import fuzz


def resolver_perfil_whisper(perfil: dict) -> tuple[str, str, str]:
    """Devuelve (dispositivo, modelo, computo) a partir del perfil activo."""
    dispositivo = perfil.get("dispositivo", "cpu")
    modelo = perfil.get("modelo_whisper", "small")
    computo = perfil.get("computo_whisper", "int8")
    if dispositivo == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                print(
                    "Aviso: se pidió 'cuda' para el reconocimiento de voz pero no hay "
                    "tarjeta gráfica disponible; se usa 'cpu'."
                )
                return "cpu", modelo, "int8"
        except ImportError:
            return "cpu", modelo, "int8"
    return dispositivo, modelo, computo


class ReconocedorVoz:
    def __init__(self, dispositivo: str, modelo: str, computo: str, idioma: str = "es"):
        from faster_whisper import WhisperModel

        self.idioma = idioma
        self._modelo = WhisperModel(modelo, device=dispositivo, compute_type=computo)

    def transcribir(self, audio: np.ndarray, frecuencia_hz: int) -> str:
        if frecuencia_hz != 16000:
            raise ValueError("faster-whisper espera audio a 16000 Hz.")
        # vad_filter=True: usa el detector de voz propio de faster-whisper
        # (Silero VAD) antes de transcribir. Sin esto, Whisper "alucina"
        # frases completas y coherentes a partir de silencio o ruido de
        # fondo puro (un comportamiento conocido del modelo) — algo muy
        # real con un micrófono de laptop siempre encendido captando el
        # ambiente del salón. Con el filtro activo, un tramo sin voz
        # real da texto vacío en vez de una frase inventada.
        segmentos, _info = self._modelo.transcribe(audio, language=self.idioma, vad_filter=True)
        return " ".join(segmento.text for segmento in segmentos).strip()


def normalizar_texto(texto: str) -> str:
    texto = texto.strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9\s]", "", texto).strip()


MAXIMO_PALABRAS_RESPUESTA = 5  # "apellido1 apellido2 presente" + margen para ruido de transcripción
UMBRAL_FUZZY_RESPUESTA = 85.0  # puntaje de rapidfuzz (0-100) para palabras largas
MINIMO_LARGO_PARA_FUZZY = 4  # palabras más cortas que esto solo aceptan coincidencia exacta


def es_respuesta_valida(texto: str, respuestas_validas: list[str]) -> bool:
    """¿El texto transcrito contiene alguna de las respuestas válidas
    configuradas (presente, aquí, acá, sí)? Descarta risas, conversaciones
    y ruido que el reconocimiento de voz haya transcrito como texto.

    También exige que la respuesta sea corta: "sí" es una palabra muy común
    en español ("a ver si...", "si quieres...") que aparece en cualquier
    frase sin significar una afirmación — confirmado en una prueba real
    ("lo vas a hacer, a ver si..." se aceptó como válida solo por contener
    "si"). Una respuesta real a la lista es una o dos palabras, no una
    oración.

    La comparación con palabras de 4 letras o más (como "presente") admite
    pequeños errores de transcripción (similitud aproximada, igual que con
    el apellido del profesor) — confirmado en una prueba real: Whisper
    transcribió "presenta" en vez de "presente" y se descartó una respuesta
    real por una sola letra. Las palabras muy cortas ("sí", "acá") solo
    aceptan coincidencia exacta: una comparación aproximada ahí sería
    demasiado floja (cualquier palabra de 2-3 letras se parece a otra)."""
    texto_normalizado = normalizar_texto(texto)
    palabras_lista = texto_normalizado.split()
    if len(palabras_lista) > MAXIMO_PALABRAS_RESPUESTA:
        return False
    for palabra in palabras_lista:
        for respuesta in respuestas_validas:
            respuesta_normalizada = normalizar_texto(respuesta)
            if len(respuesta_normalizada) < MINIMO_LARGO_PARA_FUZZY:
                if palabra == respuesta_normalizada:
                    return True
            elif fuzz.ratio(palabra, respuesta_normalizada) >= UMBRAL_FUZZY_RESPUESTA:
                return True
    return False
