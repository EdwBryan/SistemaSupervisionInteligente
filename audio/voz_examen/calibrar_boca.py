"""Calibrar cuándo una boca «habla».

    python -m audio.voz_examen.calibrar_boca

Abre la cámara y muestra en vivo el número de cada cara (movimiento de labios). Quédate
callado unos segundos (aprende cuánto se mueve tu boca sola) y luego habla: la cara se pone
verde cuando cuenta como «habla». El mínimo se cambia con AUDIO_BOCA. Q para salir.
"""

import time

import cv2

from .boca import Bocas
from .config import BOCA_FACTOR, BOCA_MIN

try:
    from configuracion.config import CAMARA     # la cámara que usa VIDEO
except ImportError:
    CAMARA = 0


def main():
    cam = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(CAMARA)
    bocas = Bocas()
    maximo = 0.0
    inicio = time.time()
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        # Sin micrófono aquí: los primeros 5 s cuentan como «callado» para aprender la base.
        bocas.actualizar(frame, voz=time.time() - inicio > 5)
        for c in bocas.visibles():
            a = c.actividad()
            maximo = max(maximo, a)
            color = (0, 200, 0) if c.habla else (150, 150, 150)
            x1, y1, x2, y2 = c.caja
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{a:.3f} / umbral {c.umbral():.3f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        fase = "quedate callado..." if time.time() - inicio <= 5 else "ahora habla"
        cv2.putText(frame, f"{fase}  minimo {BOCA_MIN:.3f} x{BOCA_FACTOR}  maximo {maximo:.3f}  (Q: salir)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Calibrar boca", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
