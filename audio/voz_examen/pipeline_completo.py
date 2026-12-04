"""Voz en el examen: pipeline completo del grupo AUDIO en un solo archivo.

Micrófono de la laptop -> Silero VAD (turnos de voz) -> ECAPA (quién habla) + Whisper (qué dijo,
nombres de la lista) -> MediaPipe (qué boca se mueve en la cámara) -> asistencia, participación,
transcripción y alertas que cruzan voz e imagen.

Es la unión de los módulos de audio/voz_examen del Sistema de Supervisión Inteligente (se genera
de ellos; si se cambia el módulo, este archivo se vuelve a generar):
https://github.com/EdwBryan/SistemaSupervisionInteligente

Uso solo con audio (sin cámara), para probar el pipeline con una grabación:
    python audio/voz_examen/pipeline_completo.py grabacion.wav

Uso dentro del sistema de video, en cada cuadro de la cámara:
    audio = SupervisorAudio(guardar_alerta=guardar_alerta)
    for tipo, detalle, ruta in audio.actualizar(cuadro, detecciones): ...
    audio.cerrar()

Requisitos: pip install numpy opencv-python sounddevice soundfile silero-vad speechbrain torchaudio
            faster-whisper rapidfuzz mediapipe
Los modelos (ECAPA, Whisper y el detector de caras) se descargan solos la primera vez.
"""

import sys

# ============================================================================
# Configuración (antes config.py)
# ============================================================================
# Parámetros del módulo de audio. Lo que no es valor por defecto de una herramienta está
# marcado como elección propia. Casi todo se puede cambiar con variables de entorno.

import os
from pathlib import Path

CARPETA = Path(__file__).resolve().parent

# Huellas de voz y lista del curso. Por defecto audio/datos/; con AUDIO_DATOS se puede apuntar
# a la carpeta data/ de aula-voz (huellas/huellas.npz, huellas/alumnos.json, alumnos.csv).
DATOS = Path(os.environ.get("AUDIO_DATOS", CARPETA / "datos"))
HUELLAS = DATOS / "huellas"
# La lista del curso: la nuestra (codigo,nombre,apellido1,apellido2) o, en la app integrada, la
# del sistema de asistencia del grupo AUDIO (columnas id / nombre_completo).
ALUMNOS_CSV = next((p for p in (DATOS / "alumnos.csv",
                                CARPETA.parent / "modelo_asistencia" / "datos" / "estudiantes.csv",
                                CARPETA.parent / "docs" / "estudiantes.csv") if p.exists()),
                   DATOS / "alumnos.csv")
DOCENTE_TXT = DATOS / "docente.txt"

# Modelos de ECAPA y Whisper (se descargan solos la primera vez; luego funciona sin internet).
MODELOS = Path(os.environ.get("AUDIO_MODELOS", CARPETA / "modelos"))
MODELO_CARA = CARPETA / "modelos" / "face_landmarker.task"
URL_MODELO_CARA = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                   "face_landmarker/float16/1/face_landmarker.task")

RESULTADOS = Path(os.environ.get("AUDIO_RESULTADOS", CARPETA / "resultados"))

# Micrófono: el del dispositivo (laptop o cámara). AUDIO_MIC = número o parte del nombre.
# AUDIO_ARCHIVO = un WAV que se reproduce como si fuera el micrófono (pruebas y demo).
DISPOSITIVO = os.environ.get("AUDIO_MIC") or None
ARCHIVO = os.environ.get("AUDIO_ARCHIVO") or None

# AUDIO_APAGADO=1: el sistema de video corre como antes, sin micrófono.
APAGADO = os.environ.get("AUDIO_APAGADO", "") not in ("", "0")

# Nombre del curso o examen, solo para el resumen entre sesiones.
CURSO = os.environ.get("AUDIO_CURSO", "")

# «examen»: hablar es sospechoso (alerta de conversación). «clase»: hablar es participar.
MODO = os.environ.get("AUDIO_MODO", "examen")

FS = 16000          # Silero VAD, ECAPA y Whisper trabajan a 16 kHz
BLOQUE = 512        # Silero VAD en vivo pide bloques de 512 muestras (32 ms) a 16 kHz

# Silero VAD: umbral por defecto de la herramienta (0.5) y su histéresis (umbral - 0.15).
VAD_ENTRA = 0.5
VAD_SALE = 0.35
# Elección propia: silencio que cierra un turno, y margen de audio antes de la voz.
SILENCIO_FIN_S = 0.4
MARGEN_S = 0.15
# Elección propia (medida en aula-voz): con menos de 0.5 s de voz la huella ECAPA es poco
# fiable; los turnos largos se cortan a 6 s para identificar sin esperar a que terminen.
SEGMENTO_MIN_S = 0.5
SEGMENTO_MAX_S = 6.0

# Umbrales de voz medidos en aula-voz (reconocimiento/config.py): con el micrófono de la laptop
# a 0.5-1 m la voz propia queda en 0.4-0.7, así que estos valores son conservadores.
UMBRAL_HUELLA = 0.30        # aceptar a un alumno de las huellas guardadas
MARGEN_LIBRE = 0.05         # el mejor le debe ganar al segundo por esto
UMBRAL_LLAMADO = 0.20       # si además dijo su nombre, basta esto
# Elección propia: misma persona dentro de la sesión (mismo micrófono, mismas condiciones).
MISMA_VOZ = 0.45
# Elección propia: por debajo de esto, la voz no es de nadie que dio asistencia → voz ajena.
VOZ_AJENA = 0.25
VOZ_AJENA_MIN_S = 1.5
# Elección propia: dice ser X, X tiene huella guardada y la voz casi no se le parece → no es X.
# (En aula-voz, la voz propia a 1-3 m no bajó de 0.2; entre voces distintas ECAPA da ~0-0.25.)
HUELLA_NO_ES = 0.12

WHISPER = os.environ.get("AUDIO_WHISPER", "small")
# Elección propia: si hay más turnos esperando, los nuevos se identifican pero no se transcriben
# (la cámara y YOLO comparten la CPU; mejor perder un subtítulo que atrasarse minutos).
MAX_COLA_TRANSCRIBIR = 3

# Alertas. TIEMPO_ALERTA es el del sistema de video (5 s) para que todo se sienta igual.
try:
    from configuracion.config import TIEMPO_ALERTA
except Exception:
    TIEMPO_ALERTA = 5
VENTANA_CONVERSACION_S = 30     # elección propia: 5 s de voz dentro de 30 s = conversación
VOZ_CON_OBJETO_S = 2.0          # elección propia: hablar 2 s con el celular/audífonos a la vista
REPETIR_ALERTA_S = 20           # elección propia: la misma alerta no se repite antes de esto

# Boca (elección propia, SIN medir todavía): se mide la apertura de labios (puntos 13-14)
# dividida entre la distancia entre los ojos (33-263), que no cambia al abrir la mandíbula.
# «Mueve la boca» = su variación en BOCA_VENTANA_S supera BOCA_FACTOR veces lo que esa misma
# cara varía cuando no hay voz (se adapta a cada persona y cámara), y nunca menos de BOCA_MIN.
# Ver los valores en vivo: python -m audio.voz_examen.calibrar_boca
BOCA_VENTANA_S = 0.8
BOCA_MIN = float(os.environ.get("AUDIO_BOCA", 0.02))
BOCA_FACTOR = 2.5
# Con la cámara lenta (YOLO en CPU da ~6 cuadros/s) hacen falta más segundos para juntar las
# muestras: se usan al menos BOCA_MUESTRAS, buscándolas hasta BOCA_VENTANA_MAX_S atrás.
BOCA_MUESTRAS = 4
BOCA_VENTANA_MAX_S = 1.6
# Las bocas se analizan a lo más BOCA_MAX_HZ veces por segundo (con la cámara lenta, en cada cuadro).
BOCA_MAX_HZ = 12
# Una cara sigue «visible» este tiempo sin verse (a 6 cuadros/s pasan ~0.17 s entre cuadros).
BOCA_VISIBLE_S = 0.6
# Si el tamaño de la cara cambia más que esto de un cuadro al otro, es otra persona (se
# cambiaron de lugar): se empieza una cara nueva, sin el nombre de la anterior.
BOCA_CAMBIO_TAMANO = 0.35

# Objetos del sistema de video que, junto con voz, son más sospechosos.
OBJETOS_COMUNICACION = {"telefono": "voz_con_telefono", "audifonos": "voz_con_audifonos"}


import sys as _sys
C = _sys.modules[__name__]   # antes «from . import config as C»


# ============================================================================
# Captura del micrófono y detección de voz (Silero VAD) (antes captura.py)
# ============================================================================
# Micrófono del dispositivo → bloques a 16 kHz → Silero VAD → turnos de voz.
#
# Corre en su propio hilo para no frenar la cámara. Entrega:
# - nivel (dBFS) y probabilidad de voz del último instante, para el panel;
# - turnos de voz (inicio, fin, audio) a una cola, para identificarlos y transcribirlos.

import queue
import threading
import time

import numpy as np



class Remuestreo:
    """De la frecuencia del micrófono a 16 kHz, por interpolación continua entre bloques."""

    def __init__(self, fs_in: int):
        self.paso = fs_in / FS
        self.pos = 0.0
        self.resto = np.zeros(0, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.paso == 1:
            return x
        x = np.concatenate([self.resto, x])
        idx = np.arange(self.pos, len(x) - 1, self.paso)
        y = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        siguiente = idx[-1] + self.paso if len(idx) else self.pos
        corte = int(siguiente)
        self.resto, self.pos = x[corte:], siguiente - corte
        return y


class Captura:
    def __init__(self):
        self.turnos: queue.Queue = queue.Queue()
        self._bloques: queue.Queue = queue.Queue(maxsize=400)
        self.nivel_db = -90.0
        self.prob_voz = 0.0
        self.hablando = False
        self.fuente = ""
        self.error = None
        self.archivo_terminado = False   # modo AUDIO_ARCHIVO: ya se reprodujo todo
        self._t0 = None          # hora (time.time) de la primera muestra
        self._n = 0              # muestras recibidas
        self._parar = threading.Event()
        self._stream = None
        self._historial = []     # [(t, voz?)] de los últimos segundos, para el panel y alertas
        self._lock = threading.Lock()

    # ---------- fuente ----------
    def iniciar(self):
        from silero_vad import load_silero_vad
        self._vad = load_silero_vad()
        if ARCHIVO:
            self.fuente = f"archivo {ARCHIVO}"
            threading.Thread(target=self._leer_archivo, daemon=True).start()
        else:
            self._abrir_micro()
        threading.Thread(target=self._procesar, daemon=True).start()

    def _abrir_micro(self):
        import sounddevice as sd
        dev = DISPOSITIVO
        if dev is not None and dev.isdigit():
            dev = int(dev)
        info = sd.query_devices(dev, kind="input")
        self.fuente = info["name"]
        for fs in (FS, int(info["default_samplerate"])):
            try:
                rs = Remuestreo(fs)
                self._stream = sd.InputStream(samplerate=fs, channels=1, dtype="float32", device=dev,
                                              blocksize=int(BLOQUE * fs / FS),
                                              callback=lambda d, *_ , rs=rs: self._recibir(rs(d[:, 0].copy())))
                self._stream.start()
                return
            except Exception as e:  # el micrófono no acepta 16 kHz: se abre a su frecuencia
                self.error = str(e)
        raise RuntimeError(f"No se pudo abrir el micrófono: {self.error}")

    def _leer_archivo(self):
        import soundfile as sf
        x, fs = sf.read(ARCHIVO, dtype="float32", always_2d=True)
        x = Remuestreo(fs)(x.mean(axis=1))
        inicio = time.time()
        for i in range(0, len(x), BLOQUE):
            if self._parar.is_set():
                return
            espera = inicio + i / FS - time.time()
            if espera > 0:
                time.sleep(espera)      # al ritmo real, como un micrófono
            self._recibir(x[i:i + BLOQUE])
        self.archivo_terminado = True

    def _recibir(self, x: np.ndarray):
        ahora = time.time()
        if self._t0 is None:
            self._t0 = ahora - len(x) / FS
        try:
            self._bloques.put_nowait((ahora, x))
        except queue.Full:      # el hilo de VAD se atrasó: se pierde audio, no la cámara
            pass

    # ---------- VAD y turnos ----------
    def _procesar(self):
        import torch
        buf = np.zeros(0, dtype=np.float32)
        audio = []              # bloques del turno en curso
        previo = []             # últimos bloques antes de la voz (margen)
        n_margen = int(MARGEN_S * FS / BLOQUE) + 1
        silencio = 0
        inicio_turno = None
        while not self._parar.is_set():
            try:
                llegada, x = self._bloques.get(timeout=0.2)
            except queue.Empty:
                continue
            buf = np.concatenate([buf, x])
            # El reloj de la tarjeta de sonido y el del sistema se separan poco a poco (y si se
            # perdió audio, de golpe). Se corrige para que la voz y el video sigan alineados.
            desfase = llegada - (self._t0 + (self._n + len(buf)) / FS)
            if abs(desfase) > 0.25:
                self._t0 += desfase
            while len(buf) >= BLOQUE:
                b, buf = buf[:BLOQUE], buf[BLOQUE:]
                t = self._t0 + self._n / FS
                self._n += BLOQUE
                p = float(self._vad(torch.from_numpy(b), FS).item())
                rms = float(np.sqrt(np.mean(b ** 2)) + 1e-9)
                self.nivel_db = 0.7 * self.nivel_db + 0.3 * 20 * np.log10(rms)
                self.prob_voz = p
                if not self.hablando:
                    previo = (previo + [b])[-n_margen:]
                    if p >= VAD_ENTRA:
                        self.hablando, silencio = True, 0
                        audio = list(previo)
                        inicio_turno = t - (len(previo) - 1) * BLOQUE / FS
                else:
                    audio.append(b)
                    silencio = silencio + 1 if p < VAD_SALE else 0
                    dur = len(audio) * BLOQUE / FS
                    termina = silencio * BLOQUE / FS >= SILENCIO_FIN_S
                    if termina or dur >= SEGMENTO_MAX_S:
                        self._entregar(inicio_turno, audio, quitar=silencio if termina else 0)
                        if termina:
                            self.hablando, previo = False, []
                        else:   # turno largo: se corta y sigue
                            inicio_turno, audio = t + BLOQUE / FS, []
                with self._lock:
                    self._historial.append((t, p >= VAD_ENTRA or self.hablando))
                    while self._historial and self._historial[0][0] < t - 60:
                        self._historial.pop(0)

    def _entregar(self, inicio, bloques, quitar=0):
        if quitar:
            bloques = bloques[:len(bloques) - max(quitar - 3, 0)]   # deja ~0.1 s de cola
        x = np.concatenate(bloques) if bloques else np.zeros(0, dtype=np.float32)
        if len(x) / FS >= SEGMENTO_MIN_S:
            self.turnos.put((inicio, inicio + len(x) / FS, x))

    def segundos_voz(self, desde: float) -> float:
        """Segundos con voz desde la hora `desde` (time.time)."""
        with self._lock:
            return sum(BLOQUE / FS for t, v in self._historial if v and t >= desde)

    def cerrar(self):
        self._parar.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass


# ============================================================================
# Huella de voz (ECAPA) y voces de la sesión (antes voces.py)
# ============================================================================
# Quién habla: huella de voz ECAPA y comparación con las huellas guardadas y las de la sesión.
#
# Las huellas guardadas (opcionales) vienen del registro de voz de aula-voz. Sin ellas, las voces
# se distinguen igual dentro de la sesión: quien da asistencia queda como referencia, y las demás
# voces se agrupan como «Voz 1», «Voz 2»…
#
# `quien` solo compara (no cambia nada); el supervisor decide a quién se atribuye el turno y
# recién entonces lo suma con `sumar`. Así un turno mal atribuido no ensucia la voz de nadie.

import json
import logging
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


warnings.filterwarnings("ignore", module="speechbrain")
logging.getLogger("speechbrain").setLevel(logging.WARNING)


@lru_cache(maxsize=1)
def ecapa():
    """ECAPA (SpeechBrain). La primera vez lo descarga en modelos/ecapa (necesita internet)."""
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    carpeta = MODELOS / "ecapa"
    origen = str(carpeta) if (carpeta / "hyperparams.yaml").exists() else "speechbrain/spkrec-ecapa-voxceleb"
    return EncoderClassifier.from_hparams(source=origen, savedir=str(carpeta), run_opts={"device": "cpu"},
                                          local_strategy=LocalStrategy.COPY)


def huella(x: np.ndarray) -> np.ndarray:
    """Vector de 192 números que resume la voz, con norma 1. x: float32 a 16 kHz."""
    import torch
    with torch.no_grad():
        v = ecapa().encode_batch(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0))
    v = v.squeeze().cpu().numpy()
    return v / np.linalg.norm(v)


def anonima(codigo: str | None) -> bool:
    return (codigo or "").startswith("voz_")


@dataclass
class Persona:
    codigo: str
    nombre: str
    v: np.ndarray       # suma de huellas de la sesión (se normaliza al comparar)
    n: int = 1

    @property
    def media(self) -> np.ndarray:
        return self.v / np.linalg.norm(self.v)


@dataclass
class Voces:
    codigos: list = field(default_factory=list)     # huellas guardadas
    nombres: list = field(default_factory=list)
    matriz: np.ndarray | None = None
    sesion: dict = field(default_factory=dict)      # codigo → Persona (oídas en esta sesión)
    anonimas: int = 0

    @classmethod
    def cargar(cls) -> "Voces":
        try:
            info = json.loads((HUELLAS / "alumnos.json").read_text(encoding="utf-8"))
            m = np.load(HUELLAS / "huellas.npz")["matriz"]
            return cls([a["codigo"] for a in info["alumnos"]], [a["nombre"] for a in info["alumnos"]],
                       m / np.linalg.norm(m, axis=1, keepdims=True))
        except FileNotFoundError:
            return cls()

    # ---------- comparar (no cambia nada) ----------
    def libre(self, v: np.ndarray) -> tuple[str | None, float]:
        """Alumno de las huellas guardadas sin pista del nombre: umbral y margen sobre el segundo."""
        if self.matriz is None or not len(self.codigos):
            return None, 0.0
        sims = self.matriz @ v
        orden = np.argsort(sims)[::-1]
        mejor = float(sims[orden[0]])
        segundo = float(sims[orden[1]]) if len(orden) > 1 else -1.0
        if mejor >= UMBRAL_HUELLA and mejor - segundo >= MARGEN_LIBRE:
            return self.codigos[int(orden[0])], mejor
        return None, mejor

    def confirma(self, v: np.ndarray, codigo: str) -> float | None:
        """Similitud con la huella guardada de `codigo` (None si no tiene huella)."""
        if self.matriz is None or codigo not in self.codigos:
            return None
        return float(self.matriz[self.codigos.index(codigo)] @ v)

    def llamado_ok(self, v: np.ndarray, codigo: str) -> bool:
        """Dijo ser `codigo`: basta UMBRAL_LLAMADO si nadie de fuera se parece claramente más
        (igual que en aula-voz)."""
        s = self.confirma(v, codigo)
        if s is None:
            return False
        return s >= UMBRAL_LLAMADO and float((self.matriz @ v).max()) - s < MARGEN_LIBRE

    def de_sesion(self, v: np.ndarray, solo=None) -> tuple[str | None, float]:
        """La persona de la sesión más parecida (entre `solo`, si se da) y su similitud."""
        cand = [(c, p) for c, p in self.sesion.items() if solo is None or c in solo]
        if not cand:
            return None, 0.0
        cod, p = max(cand, key=lambda kv: float(kv[1].media @ v))
        return cod, float(p.media @ v)

    def quien(self, v: np.ndarray) -> dict:
        """Quién habla, sin pista del nombre: huella guardada, persona ya oída o voz nueva
        (codigo None)."""
        cod, sim = self.libre(v)
        if cod:
            return {"codigo": cod, "nombre": self.nombre(cod), "similitud": round(sim, 3), "decision": "huella"}
        cod, sim = self.de_sesion(v)
        # Con alguien que ya dijo su nombre basta el umbral de huella medido en aula-voz; para
        # juntar dos voces anónimas se pide más (MISMA_VOZ).
        if cod and sim >= (MISMA_VOZ if anonima(cod) else UMBRAL_HUELLA):
            return {"codigo": cod, "nombre": self.nombre(cod), "similitud": round(sim, 3), "decision": "sesion"}
        return {"codigo": None, "nombre": "", "similitud": round(sim, 3), "decision": "nueva"}

    def nombre(self, codigo: str) -> str:
        if codigo in self.sesion:
            return self.sesion[codigo].nombre
        return self.nombres[self.codigos.index(codigo)] if codigo in self.codigos else codigo

    # ---------- cambiar ----------
    def nueva_anonima(self) -> tuple[str, str]:
        self.anonimas += 1
        return f"voz_{self.anonimas}", f"Voz {self.anonimas}"

    def sumar(self, codigo: str, nombre: str, v: np.ndarray):
        if codigo in self.sesion:
            p = self.sesion[codigo]
            p.v, p.n = p.v + v, p.n + 1
        else:
            self.sesion[codigo] = Persona(codigo, nombre, v.copy())

    def renombrar(self, viejo: str, codigo: str, nombre: str):
        """Una voz anónima resultó ser un alumno (dijo su nombre): se juntan."""
        p = self.sesion.pop(viejo, None)
        if p is None:
            return
        if codigo in self.sesion:
            self.sesion[codigo].v += p.v
            self.sesion[codigo].n += p.n
        else:
            self.sesion[codigo] = Persona(codigo, nombre, p.v, p.n)


# ============================================================================
# Transcripción (Whisper) y nombres de la lista (antes nombres.py)
# ============================================================================
# Transcripción con faster-whisper y búsqueda de nombres de la lista del curso.
#
# Copiado de aula-voz (reconocimiento/transcripcion.py), donde se midió con las grabaciones
# «nombre y presente» de 20 alumnos: con la lista del curso como pista para Whisper y emparejado
# por cómo suena, 37/40 grabaciones dan el alumno correcto.

import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np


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


# ============================================================================
# Qué boca se mueve (MediaPipe) (antes boca.py)
# ============================================================================
# Quién mueve la boca: une la voz con la imagen.
#
# Con un solo micrófono no se sabe de dónde viene la voz, pero la cámara sí ve las bocas.
# MediaPipe Face Landmarker da los puntos de cada cara. La apertura de los labios (puntos 13 a 14)
# se divide entre la distancia entre los ojos (33 a 263), que no cambia al abrir la mandíbula.
# Al hablar esa apertura cambia rápido; callado, casi nada.
#
# El umbral se adapta a cada cara: mientras no hay voz se aprende cuánto varía esa boca sola
# (respirar, sonreír, el ruido de la cámara), y «habla» es variar BOCA_FACTOR veces más.
# Si hay voz y una cara mueve la boca, esa persona está hablando; si hay voz y ninguna cara
# visible la mueve, la voz viene de fuera de la cámara.

import time
import urllib.request
from collections import deque

import numpy as np



class Cara:
    _siguiente = 1

    def __init__(self, caja):
        self.id = Cara._siguiente
        Cara._siguiente += 1
        self.caja = caja
        self.aperturas = deque()    # (t, apertura)
        self.visto = 0.0
        self.base = None            # variación de esta boca sin voz (se aprende)
        self.nombre = None          # quién es, cuando su voz coincide con su boca

    def actividad(self) -> float:
        """Variación de la apertura en la última BOCA_VENTANA_S; si la cámara va lenta y ahí no
        hay BOCA_MUESTRAS, las últimas BOCA_MUESTRAS (hasta BOCA_VENTANA_MAX_S atrás)."""
        if len(self.aperturas) < BOCA_MUESTRAS:
            return 0.0
        ultima = self.aperturas[-1][0]
        recientes = [a for t, a in self.aperturas if t >= ultima - BOCA_VENTANA_S]
        if len(recientes) < BOCA_MUESTRAS:
            recientes = [a for _, a in list(self.aperturas)[-BOCA_MUESTRAS:]]
        return float(np.std(recientes))

    def umbral(self) -> float:
        return max(BOCA_MIN, BOCA_FACTOR * (self.base or 0.0))

    @property
    def habla(self) -> bool:
        return self.actividad() >= self.umbral()

    def aprender(self, voz: bool):
        """Sin voz, lo que se mueve la boca es «quieta» para esta cara."""
        if voz or len(self.aperturas) < BOCA_MUESTRAS:
            return
        a = self.actividad()
        self.base = a if self.base is None else 0.95 * self.base + 0.05 * a


class Bocas:
    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODELO_CARA.exists():
            MODELO_CARA.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL_MODELO_CARA, MODELO_CARA)
        opciones = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODELO_CARA)),
            running_mode=vision.RunningMode.VIDEO, num_faces=4)
        self._det = vision.FaceLandmarker.create_from_options(opciones)
        self._t_ms = 0
        self.caras: list[Cara] = []

    def actualizar(self, frame_bgr, voz: bool = False):
        import mediapipe as mp
        t = time.time()
        h, w = frame_bgr.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        self._t_ms = max(self._t_ms + 1, int(t * 1000))
        r = self._det.detect_for_video(img, self._t_ms)
        vistas = []
        for puntos in r.face_landmarks:
            xs = np.array([p.x for p in puntos]) * w
            ys = np.array([p.y for p in puntos]) * h
            caja = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            ojos = np.hypot(xs[33] - xs[263], ys[33] - ys[263]) + 1e-6
            apertura = np.hypot(xs[13] - xs[14], ys[13] - ys[14]) / ojos
            vistas.append((caja, apertura))
        self._seguir(vistas, t, voz)

    def _seguir(self, vistas, t, voz):
        """Sigue cada cara por cercanía (y tamaño parecido) con la del cuadro anterior."""
        libres = list(self.caras)
        nuevas = []
        for caja, apertura in vistas:
            cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2

            def distancia(c):
                return np.hypot(cx - (c.caja[0] + c.caja[2]) / 2, cy - (c.caja[1] + c.caja[3]) / 2)

            def mismo_tamano(c):
                antes, ahora = c.caja[2] - c.caja[0], caja[2] - caja[0]
                return abs(ahora - antes) <= BOCA_CAMBIO_TAMANO * max(antes, 1)

            mejor = min(libres, key=distancia, default=None)
            if mejor is not None and distancia(mejor) < (caja[2] - caja[0]) and mismo_tamano(mejor):
                libres.remove(mejor)
                cara = mejor
            else:
                cara = Cara(caja)
            cara.caja, cara.visto = caja, t
            cara.aperturas.append((t, apertura))
            while cara.aperturas and cara.aperturas[0][0] < t - BOCA_VENTANA_MAX_S:
                cara.aperturas.popleft()
            cara.aprender(voz)
            nuevas.append(cara)
        # Una cara perdida 1 s se olvida (conserva el nombre si vuelve antes).
        self.caras = nuevas + [c for c in libres if t - c.visto < 1.0]

    def visibles(self) -> list[Cara]:
        t = time.time()
        return [c for c in self.caras if t - c.visto < BOCA_VISIBLE_S]


# ============================================================================
# Archivos de salida (CSV) (antes salida.py)
# ============================================================================
# Archivos de salida de cada sesión, en audio/resultados/<fecha_hora>/.
#
# - voces.csv          cada turno de voz con quién habló, qué dijo y qué veía la cámara
# - asistencia.csv     la lista del curso con presente/ausente, hora, cómo y foto
# - participacion.csv  por persona: intervenciones, segundos hablados, palabras
# - alertas_audio.csv  alertas de audio y de audio + video, con su captura
# - transcripcion.txt  lo dicho, con hora y hablante
#
# Los CSV van en UTF-8 con BOM para que Excel muestre bien las tildes. asistencia.csv y
# participacion.csv se reescriben con cada cambio: siempre están al día, incluso a media sesión.

import csv
from pathlib import Path

import cv2

VOCES = ["hora_inicio", "hora_fin", "duracion_s", "codigo", "hablante", "similitud", "decision", "texto",
         "palabras", "dijo_presente", "personas_en_camara", "caras_en_camara", "boca_que_habla", "origen",
         "objetos_no_permitidos", "alerta", "procesado_s"]
ASISTENCIA = ["codigo", "nombre", "estado", "hora", "como", "similitud", "foto"]
PARTICIPACION = ["codigo", "nombre", "intervenciones", "segundos_hablados", "palabras", "primera", "ultima"]
ALERTAS = ["hora", "tipo", "detalle", "captura"]


def guardar_jpg(ruta, imagen) -> bool:
    """cv2.imwrite falla en Windows si la ruta tiene tildes o ñ: se codifica y se escribe aparte."""
    ok, datos = cv2.imencode(".jpg", imagen)
    if ok:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        Path(ruta).write_bytes(datos.tobytes())
    return ok


class Salida:
    def __init__(self, carpeta: Path, alumnos: list[dict]):
        self.carpeta = carpeta
        (carpeta / "fotos").mkdir(parents=True, exist_ok=True)
        self.alumnos = alumnos
        for nombre, campos in (("voces.csv", VOCES), ("alertas_audio.csv", ALERTAS)):
            with open(carpeta / nombre, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(campos)
        self.escribir_asistencia({})
        self.escribir_participacion({})

    def _agregar(self, nombre, campos, fila: dict):
        with open(self.carpeta / nombre, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, campos, extrasaction="ignore").writerow(fila)

    def voz(self, fila: dict):
        self._agregar("voces.csv", VOCES, fila)
        if fila.get("texto"):
            with open(self.carpeta / "transcripcion.txt", "a", encoding="utf-8") as f:
                f.write(f"[{fila['hora_inicio']}] {fila['hablante']}: {fila['texto']}\n")

    def alerta(self, fila: dict):
        self._agregar("alertas_audio.csv", ALERTAS, fila)

    def _reescribir(self, nombre, campos, filas):
        tmp = self.carpeta / (nombre + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, campos, extrasaction="ignore")
            w.writeheader()
            w.writerows(filas)
        tmp.replace(self.carpeta / nombre)

    def escribir_asistencia(self, presentes: dict):
        """Todos los de la lista (ausentes incluidos) y luego los presentes que no estaban en ella."""
        filas = []
        for a in self.alumnos:
            p = presentes.get(a["codigo"])
            filas.append(p or {"codigo": a["codigo"], "nombre": a["nombre"], "estado": "ausente"})
        lista = {a["codigo"] for a in self.alumnos}
        filas += [p for c, p in presentes.items() if c not in lista]
        self._reescribir("asistencia.csv", ASISTENCIA, filas)

    def escribir_participacion(self, conteo: dict):
        filas = sorted(conteo.values(), key=lambda r: -r["segundos_hablados"])
        self._reescribir("participacion.csv", PARTICIPACION, filas)


# ============================================================================
# Supervisor: une voz, imagen y alertas (antes supervisor.py)
# ============================================================================
# SupervisorAudio: el audio dentro del mismo sistema de video.
#
# Uso (todo lo pesado corre en hilos aparte):
#
#     audio = SupervisorAudio()                 # abre el micrófono del dispositivo
#     ...en cada cuadro, después de detectar los objetos:
#     audio.actualizar(frame, detecciones)      # cruza voz con lo que ve la cámara; da alertas
#     frame = audio.dibujar(frame)              # nombre sobre quien habla + franja de audio
#     ...al salir:
#     audio.cerrar()
#
# En la página web (app integrada) se usa `dibujar_caras` (solo el nombre sobre la cara) y
# `estado()` para mostrar el resto con Streamlit.
#
# Si falta alguna librería o no hay micrófono, el video sigue igual: ningún error del audio
# detiene al video.

import csv
import queue
import threading
import time
import traceback
import unicodedata
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROJO, VERDE, AMARILLO, GRIS, BLANCO = (0, 0, 255), (0, 200, 0), (0, 200, 255), (150, 150, 150), (255, 255, 255)

NOMBRES_ALERTA = {
    "voz_con_telefono": "Habla con un telefono a la vista",
    "voz_con_audifonos": "Habla con audifonos puestos",
    "conversacion": "Conversacion durante el examen",
    "voz_fuera_de_camara": "Voz de alguien fuera de camara",
    "voz_ajena": "Voz distinta a la del alumno",
    "suplantacion": "Posible suplantacion de identidad",
}


def ascii(texto) -> str:
    """OpenCV solo dibuja ASCII: sin tildes ni ñ."""
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return t.replace("¿", "").replace("¡", "")


def hora(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


class SupervisorAudio:
    def __init__(self, guardar_alerta=None):
        """guardar_alerta(frame, tipo) -> ruta: cómo guarda las capturas el sistema de video
        (para que las alertas de audio sigan el mismo camino). Por defecto, la de VIDEO."""
        self.activo = False
        self.estado_texto = "Audio: iniciando"
        self.avisos = []
        self.listo = False
        self._guardar_alerta = guardar_alerta
        self._lock = threading.RLock()
        self._contexto = deque()            # (t, objetos, personas, caras, ids_que_hablan)
        self._alertas = queue.Queue()       # alertas que decide el hilo de voz
        self._ultima_alerta = {}
        self._solape = {}
        self._t_prev = None
        self._cuadro = 0
        self._t_boca = 0.0
        self._conv_desde = 0.0              # la voz de antes (asistencia, alerta dada) no cuenta
        self._conv_turnos = deque()         # (t0, t1) de turnos que cuentan como conversación
        self._ultimo_turno = 0.0            # fin del último turno ya procesado
        self._frame = None
        self._ocupado = False
        self._fallos = 0
        self.inicio = time.time()
        self.subtitulos = deque(maxlen=6)   # (t, hablante, texto)
        self.historial_alertas = deque(maxlen=20)
        self.alerta_visible = None
        self.presentes = {}
        self.participacion = {}
        self.bocas = None
        self.captura = None
        self.voces = None
        self.ecapa_ok = self.whisper_ok = False
        self.sesion = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.carpeta = C.RESULTADOS / self.sesion
        try:
            self._iniciar()
        except Exception as e:
            self.activo = False
            self.estado_texto = f"Audio desactivado: {e}"
            print(self.estado_texto)

    def _iniciar(self):
        self.alumnos = leer_alumnos(C.ALUMNOS_CSV)
        self.docente = C.DOCENTE_TXT.read_text(encoding="utf-8").strip() if C.DOCENTE_TXT.exists() else None
        if C.APAGADO:
            self.estado_texto = "Audio apagado (AUDIO_APAGADO=1)"
            return
        self.captura = Captura()
        self.captura.iniciar()
        try:
            self.bocas = Bocas()
        except Exception as e:
            self.avisos.append("sin deteccion de boca")
            print(f"Audio: sin detección de boca ({e})")
        self.salida = Salida(self.carpeta, self.alumnos)
        self.activo = True
        self.estado_texto = f"Mic: {self.captura.fuente}"
        print(f"Audio: micrófono «{self.captura.fuente}», modo {C.MODO}, "
              f"{len(self.alumnos)} alumnos en la lista. Resultados en {self.carpeta}")
        threading.Thread(target=self._hilo_voz, daemon=True).start()

    def _fallo(self, donde):
        """Un error del audio se anota y se sigue: el video no se detiene."""
        self._fallos += 1
        if self._fallos <= 5:
            print(f"Audio: error en {donde} (el video sigue)")
            traceback.print_exc()

    # =====================================================================
    # HILO DEL VIDEO (cada cuadro)
    # =====================================================================
    def actualizar(self, frame, detecciones) -> list[tuple[str, str, str]]:
        """Cruza la voz con lo que ve la cámara. Devuelve las alertas nuevas como
        (tipo, detalle, ruta_captura); ya quedaron guardadas."""
        if not self.activo:
            return []
        try:
            return self._actualizar(frame, detecciones)
        except Exception:
            self._fallo("actualizar")
            return []

    def _actualizar(self, frame, detecciones):
        t = time.time()
        dt = 0.0 if self._t_prev is None else min(t - self._t_prev, 0.5)
        self._t_prev = t
        self._cuadro += 1
        self._frame = frame.copy()
        voz = self.captura.hablando
        if self.bocas is not None and t - self._t_boca >= 1 / C.BOCA_MAX_HZ:
            self._t_boca = t
            try:
                self.bocas.actualizar(frame, voz)
            except Exception as e:
                self.bocas = None
                self.avisos.append("sin deteccion de boca")
                print(f"Audio: se apagó la detección de boca ({e})")
        objetos = {d["clase"] for d in detecciones}
        personas = sum(d["clase"] == "persona" for d in detecciones)
        caras = self.bocas.visibles() if self.bocas else []
        with self._lock:
            self._contexto.append((t, objetos, personas, len(caras), [c.id for c in caras if c.habla]))
            while self._contexto and self._contexto[0][0] < t - 30:
                self._contexto.popleft()

        nuevas = []
        # Voz + objeto de comunicación a la vista, al mismo tiempo.
        for objeto, tipo in C.OBJETOS_COMUNICACION.items():
            if voz and objeto in objetos:
                self._solape[tipo] = self._solape.get(tipo, 0.0) + dt
                if self._solape[tipo] >= C.VOZ_CON_OBJETO_S:
                    nuevas.append((tipo, f"{self._solape[tipo]:.1f} s hablando con {objeto} a la vista"))
                    self._solape[tipo] = 0.0
            elif objeto not in objetos:
                self._solape[tipo] = 0.0
        # Las que decidió el hilo de voz (conversación, voz ajena, fuera de cámara, suplantación).
        while not self._alertas.empty():
            nuevas.append(self._alertas.get_nowait())

        emitidas = []
        for tipo, detalle in nuevas:
            if t - self._ultima_alerta.get(tipo, 0) < C.REPETIR_ALERTA_S:
                continue
            self._ultima_alerta[tipo] = t
            ruta = self._guardar_captura(frame, tipo)
            self.salida.alerta({"hora": hora(t), "tipo": tipo, "detalle": detalle, "captura": ruta})
            texto = f"{NOMBRES_ALERTA.get(tipo, tipo)} ({detalle})"
            with self._lock:
                self.alerta_visible = (t, texto)
                self.historial_alertas.appendleft({"hora": hora(t), "tipo": tipo, "texto": texto, "captura": ruta})
            print(f"ALERTA AUDIO: {tipo} - {detalle}")
            emitidas.append((tipo, detalle, ruta))
        return emitidas

    def _voz_conversacion(self, t) -> float:
        """Segundos de conversación en la ventana: los turnos ya procesados que cuentan (sin
        asistencia ni docente) más la voz en vivo que todavía no se procesó."""
        desde = max(t - C.VENTANA_CONVERSACION_S, self._conv_desde)
        with self._lock:
            hechos = sum(max(0.0, b - max(a, desde)) for a, b in self._conv_turnos)
        return hechos + self.captura.segundos_voz(max(desde, self._ultimo_turno))

    def _contar_conversacion(self, t0, t1):
        """Examen: TIEMPO_ALERTA segundos de voz en la ventana = conversación. Se decide con los
        turnos ya procesados, para no contar la asistencia ni al docente."""
        with self._lock:
            self._conv_turnos.append((t0, t1))
            desde = max(t1 - C.VENTANA_CONVERSACION_S, self._conv_desde)
            while self._conv_turnos and self._conv_turnos[0][1] < desde:
                self._conv_turnos.popleft()
            s = sum(max(0.0, b - max(a, desde)) for a, b in self._conv_turnos)
            if s >= C.TIEMPO_ALERTA:
                self._conv_desde = t1
                self._conv_turnos.clear()
                self._alertas.put(("conversacion", f"{s:.0f} s de voz en {C.VENTANA_CONVERSACION_S} s"))

    def _guardar_captura(self, frame, tipo) -> str:
        """Con la función del sistema de video (misma carpeta de alertas y mismo sonido)."""
        try:
            if self._guardar_alerta is None:
                from modulos.registro import guardar_alerta
                self._guardar_alerta = guardar_alerta
            return str(self._guardar_alerta(frame.copy(), tipo))
        except Exception:
            ruta = self.carpeta / "fotos" / f"alerta_{tipo}_{datetime.now():%H-%M-%S}.jpg"
            guardar_jpg(ruta, frame)
            return str(ruta)

    # =====================================================================
    # HILO DE VOZ (cada turno): quién habló, qué dijo, dónde estaba
    # =====================================================================
    def _hilo_voz(self):
        try:
            self.voces = Voces.cargar()
            huella(np.zeros(C.FS, dtype=np.float32))        # carga ECAPA
            self.ecapa_ok = True
        except Exception as e:
            self.voces = Voces()
            self.avisos.append("sin huella de voz")
            print(f"Audio: sin huella de voz ({e})")
        try:
            transcribir(np.zeros(C.FS, dtype=np.float32), self.alumnos)  # carga Whisper
            self.whisper_ok = True
        except Exception as e:
            self.avisos.append("sin transcripcion")
            print(f"Audio: sin transcripción ({e})")
        self.listo = True
        while True:
            t0, t1, x = self.captura.turnos.get()
            self._ocupado = True
            try:
                self._turno(t0, t1, x)
            except Exception:
                self._fallo("turno de voz")
            finally:
                self._ocupado = False

    def _contexto_entre(self, t0, t1) -> dict:
        with self._lock:
            ctx = [c for c in self._contexto if t0 - 0.2 <= c[0] <= t1 + 0.2]
        if not ctx:
            return {"objetos": set(), "personas": 0, "caras": 0, "habla": None, "frac_boca": 0.0}
        cuenta = {}
        for c in ctx:
            for i in c[4]:
                cuenta[i] = cuenta.get(i, 0) + 1
        habla = max(cuenta, key=cuenta.get) if cuenta else None
        return {"objetos": set().union(*(c[1] for c in ctx)), "personas": max(c[2] for c in ctx),
                "caras": max(c[3] for c in ctx),
                "habla": habla if habla and cuenta[habla] >= 0.2 * len(ctx) else None,
                "frac_boca": sum(bool(c[4]) for c in ctx) / len(ctx)}

    def _identidad(self, v, txt) -> tuple[dict, str | None, list]:
        """A quién se atribuye el turno, si da asistencia (y cómo) y alertas de identidad."""
        alertas = []
        nombrado = txt["nombres"][0][0] if len(txt["nombres"]) == 1 else None

        if v is None:       # sin ECAPA: solo el texto
            if nombrado and (txt["presente"] or C.MODO == "examen"):
                return ({"codigo": nombrado["codigo"], "nombre": nombrado["nombre"], "similitud": "",
                         "decision": "nombre"}, "nombre", alertas)
            return {"codigo": "voz", "nombre": "Voz", "similitud": "", "decision": "sin_huella"}, None, alertas

        q = self.voces.quien(v)
        if self.docente and q["codigo"] == self.docente:
            return q, None, alertas            # el docente llama nombres: no es asistencia

        se_presenta = nombrado and (txt["presente"] or C.MODO == "examen")
        if se_presenta:
            cod_n, nom_n = nombrado["codigo"], nombrado["nombre"]
            conf = self.voces.confirma(v, cod_n)                       # su huella guardada
            ses = self.voces.sesion.get(cod_n)
            sim_ses = float(ses.media @ v) if ses else None            # su voz en esta sesión
            if q["codigo"] == cod_n or self.voces.llamado_ok(v, cod_n):
                sim = conf if conf is not None else sim_ses
                return ({"codigo": cod_n, "nombre": nom_n, "similitud": round(sim or q["similitud"], 3),
                         "decision": "huella" if conf is not None else "sesion"}, "nombre y voz", alertas)
            if q["decision"] == "huella":
                alertas.append(("suplantacion", f"dice ser {nom_n} pero la voz es de {q['nombre']}"))
                return q, None, alertas
            if sim_ses is not None and sim_ses < C.VOZ_AJENA:
                alertas.append(("suplantacion", f"otra voz dice ser {nom_n} (parecido {sim_ses:.2f})"))
                return q, None, alertas
            if q["decision"] == "sesion" and not anonima(q["codigo"]) and q["similitud"] >= C.MISMA_VOZ:
                alertas.append(("suplantacion", f"la voz de {q['nombre']} dice ser {nom_n}"))
                return q, None, alertas
            if conf is not None and conf < C.HUELLA_NO_ES:
                alertas.append(("suplantacion", f"dice ser {nom_n} pero su voz no se parece ({conf:.2f})"))
                return q, None, alertas
            # Se le cree al nombre. Si era una voz anónima de la sesión, ahora tiene nombre.
            if q["decision"] == "sesion" and anonima(q["codigo"]):
                self.voces.renombrar(q["codigo"], cod_n, nom_n)
            como = "nombre" if conf is None else "nombre (voz no confirmada)"
            return ({"codigo": cod_n, "nombre": nom_n, "similitud": round(conf if conf is not None else q["similitud"], 3),
                     "decision": "nombre"}, como, alertas)

        if txt["presente"] and (q["decision"] == "huella" or not self.alumnos):
            return q, "voz", alertas
        return q, None, alertas

    def _turno(self, t0, t1, x):
        dur = t1 - t0
        ctx = self._contexto_entre(t0, t1)
        txt = {"texto": "", "presente": False, "nombres": []}
        if self.whisper_ok and self.captura.turnos.qsize() < C.MAX_COLA_TRANSCRIBIR:
            txt = transcribir(x, self.alumnos)
        v = huella(x) if self.ecapa_ok else None
        q, como, alertas = self._identidad(v, txt)
        if q["codigo"] is None:                 # voz nueva en la sesión
            q["codigo"], q["nombre"] = self.voces.nueva_anonima()
        if v is not None:
            self.voces.sumar(q["codigo"], q["nombre"], v)
        if como:
            self._marcar(q, como, t0, ctx)
        es_docente = bool(self.docente) and q["codigo"] == self.docente

        # ---- Dónde estaba quien habló (boca en cámara) ----
        if self.bocas is None:
            origen = "sin_dato"
        elif ctx["caras"] == 0:
            origen = "sin_cara"
        elif ctx["habla"] is not None or ctx["frac_boca"] >= 0.2:
            origen = "en_camara"
        else:
            origen = "fuera_de_camara"
        if ctx["habla"] is not None and self.bocas is not None:
            for c in list(self.bocas.caras):
                if c.id == ctx["habla"]:
                    c.nombre = q["nombre"]

        # ---- Alertas que dependen de quién es ----
        if C.MODO == "examen" and not es_docente and not como and not txt["presente"]:
            self._contar_conversacion(t0, t1)
        self._ultimo_turno = max(self._ultimo_turno, t1)
        if C.MODO == "examen" and not es_docente and dur >= 1.0:
            if origen == "fuera_de_camara":
                alertas.append(("voz_fuera_de_camara", f"{dur:.1f} s de voz y nadie en camara mueve la boca"))
            if v is not None and self.presentes and q["codigo"] not in self.presentes and dur >= C.VOZ_AJENA_MIN_S:
                refs = [float(self.voces.sesion[c].media @ v) for c in self.presentes if c in self.voces.sesion]
                if refs and max(refs) < C.VOZ_AJENA:
                    alertas.append(("voz_ajena", f"{q['nombre']}, parecido {max(refs):.2f} con quien dio asistencia"))
        for a in alertas:
            self._alertas.put(a)

        # ---- Salidas ----
        no_permitidos = sorted(ctx["objetos"] - {"persona", "mochila", "laptop"})
        palabras = len(txt["texto"].split())
        self.salida.voz({
            "hora_inicio": hora(t0), "hora_fin": hora(t1), "duracion_s": round(dur, 2),
            "codigo": q["codigo"], "hablante": q["nombre"], "similitud": q["similitud"],
            "decision": q["decision"], "texto": txt["texto"], "palabras": palabras,
            "dijo_presente": int(txt["presente"]), "personas_en_camara": ctx["personas"],
            "caras_en_camara": ctx["caras"], "boca_que_habla": ctx["habla"] or "", "origen": origen,
            "objetos_no_permitidos": " ".join(no_permitidos), "alerta": " ".join(a for a, _ in alertas),
            "procesado_s": round(time.time() - t1, 2)})
        with self._lock:
            p = self.participacion.setdefault(q["codigo"], {
                "codigo": q["codigo"], "nombre": q["nombre"], "intervenciones": 0,
                "segundos_hablados": 0.0, "palabras": 0, "primera": hora(t0)})
            p.update(nombre=q["nombre"], ultima=hora(t1), intervenciones=p["intervenciones"] + 1,
                     segundos_hablados=round(p["segundos_hablados"] + dur, 2), palabras=p["palabras"] + palabras)
            # Si una voz anónima resultó ser un alumno, se le pasa lo que ya había hablado.
            for viejo in [c for c in self.participacion if anonima(c) and c not in self.voces.sesion]:
                r = self.participacion.pop(viejo)
                d = self.participacion[q["codigo"]]
                d.update(intervenciones=d["intervenciones"] + r["intervenciones"], primera=r["primera"],
                         segundos_hablados=round(d["segundos_hablados"] + r["segundos_hablados"], 2),
                         palabras=d["palabras"] + r["palabras"])
            self.salida.escribir_participacion(dict(self.participacion))
            if txt["texto"]:
                self.subtitulos.append((time.time(), q["nombre"], txt["texto"]))

    def _marcar(self, quien, como, t, ctx):
        with self._lock:
            if quien["codigo"] in self.presentes:
                return
            foto = ""
            if self._frame is not None:
                foto = str(self.carpeta / "fotos" / f"asistencia_{quien['codigo']}.jpg")
                guardar_jpg(foto, self._recorte_cara(self._frame, ctx["habla"]))
            self.presentes[quien["codigo"]] = {
                "codigo": quien["codigo"], "nombre": quien["nombre"], "estado": "presente", "hora": hora(t),
                "como": como, "similitud": quien["similitud"], "foto": foto}
            self.salida.escribir_asistencia(dict(self.presentes))
        print(f"ASISTENCIA: {quien['nombre']} ({como})")

    def _recorte_cara(self, frame, id_cara):
        """La foto de asistencia: la cara que movía la boca, con margen; si no, el cuadro entero."""
        if self.bocas is None or id_cara is None:
            return frame
        for c in list(self.bocas.caras):
            if c.id == id_cara:
                x1, y1, x2, y2 = c.caja
                m = int(0.4 * (x2 - x1))
                h, w = frame.shape[:2]
                return frame[max(0, y1 - m):min(h, y2 + m), max(0, x1 - m):min(w, x2 + m)]
        return frame

    # =====================================================================
    # ESTADO (para la página web) Y DIBUJO (para la ventana de OpenCV)
    # =====================================================================
    def estado(self) -> dict:
        """Todo lo que muestra el panel, en un diccionario (copia segura entre hilos)."""
        t = time.time()
        if not self.activo:
            return {"activo": False, "mensaje": self.estado_texto}
        with self._lock:
            return {
                "activo": True, "mensaje": self.estado_texto, "listo": self.listo, "avisos": list(self.avisos),
                "modo": C.MODO, "nivel_db": self.captura.nivel_db, "hablando": self.captura.hablando,
                "sin_senal": (self.captura.nivel_db < -85 and t - self.inicio > 5
                              and not self.captura.archivo_terminado),
                "voz_s": self._voz_conversacion(t) if C.MODO == "examen" else None,
                "tiempo_alerta": C.TIEMPO_ALERTA,
                "quien_habla": [c.nombre or "?" for c in (self.bocas.visibles() if self.bocas else [])
                                if c.habla and self.captura.hablando],
                "presentes": list(self.presentes.values()), "total_lista": len(self.alumnos),
                "subtitulos": [(hora(ts), q, s) for ts, q, s in self.subtitulos],
                "participacion": sorted(self.participacion.values(), key=lambda r: -r["segundos_hablados"]),
                "alertas": list(self.historial_alertas), "carpeta": str(self.carpeta),
            }

    def dibujar_caras(self, frame, con_nombre=True):
        """Recuadro verde sobre la cara que mueve la boca mientras se oye voz, con su nombre
        (con_nombre=False cuando las caras se muestran difuminadas por privacidad)."""
        if not self.activo or self.bocas is None:
            return frame
        try:
            hablando = self.captura.hablando
            for c in self.bocas.visibles():
                x1, y1, x2, y2 = c.caja
                if c.habla and hablando:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), VERDE, 2)
                    texto = f"Habla: {c.nombre or '?'}" if con_nombre else "Habla"
                    cv2.putText(frame, ascii(texto), (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, VERDE, 2, cv2.LINE_AA)
                elif c.nombre and con_nombre:
                    cv2.putText(frame, ascii(c.nombre.split()[0]), (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRIS, 1, cv2.LINE_AA)
        except Exception:
            self._fallo("dibujar_caras")
        return frame

    def dibujar(self, frame):
        """Nombre sobre la cara que habla y franja de audio debajo del video."""
        try:
            return self._dibujar(self.dibujar_caras(frame))
        except Exception:
            self._fallo("dibujar")
            return frame

    def _dibujar(self, frame):
        e = self.estado()
        h, w = frame.shape[:2]
        panel = np.full((112, w, 3), 30, dtype=np.uint8)
        f, s = cv2.FONT_HERSHEY_SIMPLEX, 0.5

        def escribir(texto, x, y, color=BLANCO, escala=s, grosor=1):
            texto = ascii(texto)
            while len(texto) > 4 and cv2.getTextSize(texto, f, escala, grosor)[0][0] > w - x - 8:
                texto = texto[:-4] + "..."
            cv2.putText(panel, texto, (x, y), f, escala, color, grosor, cv2.LINE_AA)

        if not e["activo"]:
            escribir(e["mensaje"], 10, 25, GRIS)
            return np.vstack([frame, panel])

        # Fila 1: nivel del micrófono, voz y contador (como el «Tiempo: Xs / 5s» del video)
        nivel = float(np.clip((e["nivel_db"] + 60) / 60, 0, 1))
        cv2.rectangle(panel, (10, 10), (130, 24), GRIS, 1)
        cv2.rectangle(panel, (11, 11), (11 + int(118 * nivel), 23), VERDE if nivel < 0.85 else ROJO, -1)
        if e["hablando"]:
            cv2.circle(panel, (148, 17), 6, ROJO, -1)
            escribir("VOZ", 160, 22, ROJO, grosor=2)
        else:
            escribir("silencio", 160, 22, GRIS)
        if e["voz_s"] is not None:
            escribir(f"Voz: {int(e['voz_s'])}s / {e['tiempo_alerta']}s", 240, 22,
                     ROJO if e["voz_s"] >= e["tiempo_alerta"] else VERDE)
        estado = "cargando modelos de voz..." if not e["listo"] else "; ".join(e["avisos"]) or e["modo"]
        if e["sin_senal"]:
            estado = "mic sin senal: revisa AUDIO_MIC"
        escribir(estado, 400, 22, AMARILLO if not e["listo"] or e["avisos"] or e["sin_senal"] else GRIS, 0.42)

        # Fila 2: asistencia
        if e["presentes"]:
            txt = ", ".join(f"{p['nombre']} {p['hora'][:5]}" for p in e["presentes"][-2:])
            total = f" ({len(e['presentes'])}/{e['total_lista']})" if e["total_lista"] else ""
            escribir(f"Asistencia{total}: {txt}", 10, 48, VERDE)
        else:
            escribir("Asistencia: diga su nombre y 'presente'", 10, 48, AMARILLO)

        # Fila 3: subtítulo
        if self.subtitulos and time.time() - self.subtitulos[-1][0] < 12:
            _, quien, texto = self.subtitulos[-1]
            escribir(f"{quien}: {texto}", 10, 74)

        # Fila 4: última alerta de audio
        if self.alerta_visible and time.time() - self.alerta_visible[0] < 8:
            escribir(f"ALERTA: {self.alerta_visible[1]}", 10, 100, ROJO, 0.5, 2)
        return np.vstack([frame, panel])

    # =====================================================================
    # CIERRE
    # =====================================================================
    def cerrar(self):
        if not self.activo:
            return
        self.activo = False
        self.captura.cerrar()
        # Que no se pierda el último turno: se espera a que termine de procesarse (máx. 15 s).
        limite = time.time() + 15
        if self.listo and (not self.captura.turnos.empty() or self._ocupado):
            print("Audio: terminando de procesar la última voz...")
        while self.listo and (not self.captura.turnos.empty() or self._ocupado) and time.time() < limite:
            time.sleep(0.1)
        with self._lock:
            self.salida.escribir_asistencia(dict(self.presentes))
            self.salida.escribir_participacion(dict(self.participacion))
            self._resumen_sesion()
        print(f"Audio: resultados en {self.carpeta}")

    def _resumen_sesion(self):
        """Una fila por sesión (y otra por persona) en CSV que se acumulan entre sesiones:
        así se compara qué clase o examen tuvo más participación."""
        fin = time.time()
        alertas = sum(1 for _ in open(self.carpeta / "alertas_audio.csv", encoding="utf-8-sig")) - 1
        fila = {"sesion": self.sesion, "curso": C.CURSO, "modo": C.MODO, "inicio": hora(self.inicio),
                "fin": hora(fin), "minutos": round((fin - self.inicio) / 60, 1),
                "presentes": len(self.presentes), "en_lista": len(self.alumnos),
                "personas_que_hablaron": len(self.participacion),
                "intervenciones": sum(p["intervenciones"] for p in self.participacion.values()),
                "segundos_hablados": round(sum(p["segundos_hablados"] for p in self.participacion.values()), 1),
                "palabras": sum(p["palabras"] for p in self.participacion.values()), "alertas": alertas}
        _agregar_csv(C.RESULTADOS / "resumen_sesiones.csv", fila)
        for p in self.participacion.values():
            _agregar_csv(C.RESULTADOS / "participacion_historial.csv",
                         {"sesion": self.sesion, "curso": C.CURSO, **{k: p.get(k, "") for k in
                          ("codigo", "nombre", "intervenciones", "segundos_hablados", "palabras")},
                          "asistio": int(p["codigo"] in self.presentes)})


def _agregar_csv(ruta: Path, fila: dict):
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8-sig" if nuevo else "utf-8") as f:
        w = csv.DictWriter(f, list(fila))
        if nuevo:
            w.writeheader()
        w.writerow(fila)


# ============================================================================
# Precarga de modelos (antes __init__.py)
# ============================================================================

import threading




def precargar(esperar=False):
    """Carga ECAPA y Whisper en segundo plano (como el precalentado de YOLO), para que la
    primera voz no espere a los modelos. Si falla, el supervisor lo reintenta y lo avisa."""

    if APAGADO:
        return

    def cargar():
        try:
            import numpy as np
            huella(np.zeros(FS, dtype=np.float32))
            transcribir(np.zeros(FS, dtype=np.float32), [])
        except Exception:
            pass

    hilo = threading.Thread(target=cargar, daemon=True)
    hilo.start()
    if esperar:
        hilo.join()


# ==============================================================================
# Prueba del pipeline con una grabación (sin cámara)
# ==============================================================================
def _probar_con_audio(ruta):
    import time as _t
    import numpy as _np
    global ARCHIVO
    ARCHIVO = str(ruta)                     # la grabación hace de micrófono
    precargar(esperar=True)
    audio = SupervisorAudio()
    if not audio.activo:
        print("No se pudo iniciar:", audio.estado_texto)
        return
    negro = _np.zeros((480, 640, 3), _np.uint8)     # sin cámara: cuadro vacío
    while not audio.captura.archivo_terminado:
        for tipo, detalle, _ruta in audio.actualizar(negro, []):
            print(f"ALERTA {tipo}: {detalle}")
        _t.sleep(0.05)
    _t.sleep(1.0)
    audio.cerrar()
    carpeta = getattr(audio, "carpeta", RESULTADOS)
    print("\nTranscripción:")
    try:
        print((carpeta / "transcripcion.txt").read_text(encoding="utf-8").strip() or "(no se oyó voz)")
    except OSError:
        print("(no se oyó voz)")
    print("\nArchivos (asistencia, voces, participación, alertas):", carpeta)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python audio/voz_examen/pipeline_completo.py grabacion.wav")
        sys.exit(1)
    _probar_con_audio(sys.argv[1])
