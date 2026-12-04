"""Quién mueve la boca: une la voz con la imagen.

Con un solo micrófono no se sabe de dónde viene la voz, pero la cámara sí ve las bocas.
MediaPipe Face Landmarker da los puntos de cada cara. La apertura de los labios (puntos 13 a 14)
se divide entre la distancia entre los ojos (33 a 263), que no cambia al abrir la mandíbula.
Al hablar esa apertura cambia rápido; callado, casi nada.

El umbral se adapta a cada cara: mientras no hay voz se aprende cuánto varía esa boca sola
(respirar, sonreír, el ruido de la cámara), y «habla» es variar BOCA_FACTOR veces más.
Si hay voz y una cara mueve la boca, esa persona está hablando; si hay voz y ninguna cara
visible la mueve, la voz viene de fuera de la cámara.
"""

import time
import urllib.request
from collections import deque

import numpy as np

from .config import (BOCA_CAMBIO_TAMANO, BOCA_FACTOR, BOCA_MIN, BOCA_MUESTRAS, BOCA_VENTANA_MAX_S,
                     BOCA_VENTANA_S, BOCA_VISIBLE_S, MODELO_CARA, URL_MODELO_CARA)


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
