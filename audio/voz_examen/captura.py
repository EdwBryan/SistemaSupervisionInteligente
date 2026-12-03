"""Micrófono del dispositivo → bloques a 16 kHz → Silero VAD → turnos de voz.

Corre en su propio hilo para no frenar la cámara. Entrega:
- nivel (dBFS) y probabilidad de voz del último instante, para el panel;
- turnos de voz (inicio, fin, audio) a una cola, para identificarlos y transcribirlos.
"""

import queue
import threading
import time

import numpy as np

from .config import (ARCHIVO, BLOQUE, DISPOSITIVO, FS, MARGEN_S, SEGMENTO_MAX_S, SEGMENTO_MIN_S,
                     SILENCIO_FIN_S, VAD_ENTRA, VAD_SALE)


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
