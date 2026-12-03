"""Transcripción con faster-whisper y búsqueda de nombres de la lista del curso.

Copiado de aula-voz (reconocimiento/transcripcion.py), donde se midió con las grabaciones
«nombre y presente» de 20 alumnos: con la lista del curso como pista para Whisper y emparejado
por cómo suena, 37/40 grabaciones dan el alumno correcto.
"""

import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import ALUMNOS_CSV, FS, MODELOS, WHISPER

RESPUESTAS = ("presente", "presentes", "aqui", "aca")
VACIAS = set(RESPUESTAS) | {"de", "del", "la", "el", "y", "profe", "profesor", "si", "ya", "a"}
# Frases que Whisper inventa sobre silencio o ruido.
ALUCINACIONES = ("suscrib", "amara.org", "subtitulos", "proximo video", "gracias por ver", "like")
PARECIDO_NOMBRE = 80
EMPATE = 5
MAX_PALABRAS = 6


def normalizar(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]+", " ", t).strip()


def fonetica(palabra: str) -> str:
    """Cómo suena en español: h muda, b=v, s=z=c(e,i), y=ll, k=c=qu; sin letras dobles."""
    w = palabra.replace("ll", "y").replace("qu", "k").replace("v", "b").replace("z", "s")
    w = re.sub(r"c([ei])", r"s\1", w).replace("c", "k").replace("h", "")
    return re.sub(r"(.)\1", r"\1", w)


def es_respuesta(palabra: str) -> bool:
    from rapidfuzz import fuzz
    p = normalizar(palabra)
    return any(fuzz.ratio(p, r) >= 75 for r in RESPUESTAS)


def es_alucinacion(texto: str) -> bool:
    t = normalizar(texto)
    return any(a.replace(".", " ") in t for a in ALUCINACIONES)


def leer_alumnos(ruta: Path | None = ALUMNOS_CSV) -> list[dict]:
    """Lista del curso: codigo, nombre y, si están, apellido1 y apellido2."""
    if not ruta or not Path(ruta).exists():
        return []
    with open(ruta, encoding="utf-8-sig") as f:
        filas = [{k.strip().lower(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    alumnos = []
    for r in filas:     # acepta codigo/id y nombre/nombre_completo (lista del otro sistema)
        nombre = r.get("nombre") or r.get("nombre_completo") or (r.get("id") or "").replace("_", " ").title()
        codigo = r.get("codigo") or r.get("id") or "_".join(normalizar(nombre).split())
        if nombre:
            alumnos.append({**r, "codigo": codigo, "nombre": nombre})
    for a in alumnos:
        palabras = normalizar(a["nombre"]).split()
        apellidos = normalizar(f"{a.get('apellido1', '')} {a.get('apellido2', '')}").split() or palabras[-2:]
        a["_apellidos"] = [fonetica(w) for w in apellidos]
        a["_nombres"] = [fonetica(w) for w in palabras if w not in apellidos]
    return alumnos


def prompt(alumnos: list[dict]) -> str:
    """Pista para Whisper: los nombres del curso, para que los escriba bien."""
    if not alumnos:
        return "El profesor pasa lista: dice nombres y apellidos y los alumnos responden presente."
    return "Lista de clase. " + ", ".join(a["nombre"] for a in alumnos) + ". Presente."


def nombres_dichos(texto: str, alumnos: list[dict]) -> list[tuple[dict, float]]:
    """Alumnos cuyo nombre se dijo en el texto, del más parecido al menos.

    Hace falta que algún apellido se parezca al menos PARECIDO_NOMBRE. Entre esos, gana quien
    tiene más apellidos dichos y, si también se dijo, su nombre de pila. Con un apellido
    compartido («García») y nada más, salen todos los que lo llevan.
    Medido (umbral 80): 37/40 grabaciones «nombre y presente» dan el alumno correcto y único,
    las 8 llamadas del profesor en la prueba del compañero (el apellido doble mal transcrito)
    dan el alumno correcto, y frases sueltas («Hola Luis», «Esta vez detecto») no dan a nadie."""
    from rapidfuzz import fuzz
    dichas = [fonetica(w) for w in normalizar(texto).split() if w not in VACIAS and len(w) > 1]
    # Más de 6 palabras ya no es una llamada ni una respuesta, es una frase de la clase.
    if not dichas or len(dichas) > MAX_PALABRAS or not alumnos:
        return []
    junto = "".join(dichas)
    puntos = []
    for a in alumnos:
        por_apellido = [max(fuzz.ratio(d, x) for d in dichas) for x in a["_apellidos"]]
        junto_ap = fuzz.partial_ratio("".join(a["_apellidos"]), junto) if len(junto) >= 6 else 0
        if max(max(por_apellido), junto_ap) < PARECIDO_NOMBRE:
            continue
        de_pila = max((max(fuzz.ratio(d, x) for d in dichas) for x in a["_nombres"]), default=0)
        # Hacen falta 2 palabras del nombre (dos apellidos, o nombre y apellido), o una sola muy
        # larga y casi exacta («Villanueva»). Una palabra corta parecida a un apellido no basta:
        # en el aula «Tres» daba un apellido que empieza igual.
        palabras_bien = sum(p >= PARECIDO_NOMBRE for p in por_apellido) + (de_pila >= PARECIDO_NOMBRE)
        una_larga = any(p >= 90 and len(x) >= 7 for p, x in zip(por_apellido, a["_apellidos"]))
        if palabras_bien < 2 and not una_larga and junto_ap < 90:
            continue
        puntos.append((a, round(sum(por_apellido) / len(por_apellido)
                                + (0.5 * de_pila if de_pila >= PARECIDO_NOMBRE else 0), 1)))
    if not puntos:
        return []
    puntos.sort(key=lambda p: -p[1])
    return [(a, p) for a, p in puntos if p >= puntos[0][1] - EMPATE]


def es_llamada(texto: str, alumnos: list[dict]) -> bool:
    """Se nombró a alguien de la lista sin responder «presente»: quien habla está llamando."""
    return bool(nombres_dichos(texto, alumnos)) and not any(es_respuesta(w) for w in texto.split())




_dispositivo = None


@lru_cache(maxsize=1)
def _modelo(dispositivo: str):
    from faster_whisper import WhisperModel
    tipo = "float16" if dispositivo == "cuda" else "int8"
    return WhisperModel(WHISPER, device=dispositivo, compute_type=tipo, download_root=str(MODELOS / "whisper"))


def modelo():
    """Whisper con la tarjeta NVIDIA si hay y funciona; si no, en la CPU."""
    global _dispositivo
    if _dispositivo is None:
        _dispositivo = "cpu"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                _dispositivo = "cuda"
        except Exception:
            pass
    return _modelo(_dispositivo)


def _transcribir(x, pista):
    segs, _ = modelo().transcribe(x, language="es", beam_size=5, vad_filter=False,
                                  condition_on_previous_text=False, temperature=0.0, initial_prompt=pista)
    return list(segs)


def transcribir(x: np.ndarray, alumnos: list[dict]) -> dict:
    """Un turno ya recortado por el VAD. Devuelve texto, si dijo «presente» y a quién nombró."""
    global _dispositivo
    pad = np.zeros(int(0.3 * FS), dtype=np.float32)
    x = np.concatenate([pad, x.astype(np.float32), pad])
    try:
        segs = _transcribir(x, prompt(alumnos))
    except Exception:
        if _dispositivo != "cuda":
            raise
        # En Windows a veces hay tarjeta pero faltan las DLL de CUDA: se sigue en la CPU.
        _dispositivo = "cpu"
        segs = _transcribir(x, prompt(alumnos))
    texto = " ".join(s.text.strip() for s in segs).strip()
    if not texto or es_alucinacion(texto) or (segs and min(s.no_speech_prob for s in segs) > 0.6):
        return {"texto": "", "presente": False, "nombres": []}
    return {"texto": texto, "presente": any(es_respuesta(w) for w in texto.split()),
            "nombres": [(a, p) for a, p in nombres_dichos(texto, alumnos)]}
