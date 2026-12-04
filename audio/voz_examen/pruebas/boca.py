"""Prueba de la detección de boca sin cámara: caras y aperturas simuladas.

    python -m audio.voz_examen.pruebas.boca

Usa el mismo seguimiento de caras de boca.py (sin MediaPipe). Comprueba que «habla» funciona
con la cámara lenta (6 cuadros/s, YOLO en CPU) y rápida (25 cuadros/s), que una boca quieta no
cuenta como «habla», y que si otra persona toma el lugar (cara de otro tamaño) empieza sin el
nombre de la anterior.
"""

import sys

import numpy as np

from ..boca import Bocas

CAJA = (100, 100, 200, 200)


def bocas_vacias():
    b = Bocas.__new__(Bocas)     # sin cargar MediaPipe
    b.caras = []
    return b


def simular(fps, hablando, segundos=3.0, semilla=0):
    """Fracción de cuadros en que la cara cuenta como «habla» mientras se oye voz."""
    rng = np.random.default_rng(semilla)
    b = bocas_vacias()
    t = 0.0
    while t < 2.0:                                   # callado y sin voz: aprende su base
        b._seguir([(CAJA, 0.05 + rng.normal(0, 0.004))], t, voz=False)
        t += 1 / fps
    habla = []
    while t < 2.0 + segundos:                        # hay voz en el aula
        # Al hablar, los labios se abren y cierran sílaba a sílaba (~4 por segundo)
        silaba = 0.09 * rng.random() if hablando else 0.0
        b._seguir([(CAJA, 0.05 + silaba + rng.normal(0, 0.004))], t, voz=True)
        habla.append(b.caras[0].habla)
        t += 1 / fps
    return float(np.mean(habla))


def cambio_de_persona():
    b = bocas_vacias()
    b._seguir([((100, 100, 200, 200), 0.05)], 0.0, False)
    primera = b.caras[0]
    primera.nombre = "Alumno A"
    b._seguir([((105, 100, 205, 200), 0.05)], 0.2, False)    # se movió un poco: la misma
    misma = b.caras[0]
    b._seguir([((90, 80, 250, 240), 0.05)], 0.4, False)      # cara 60 % más grande: otra persona
    otra = b.caras[0]
    return misma is primera and otra is not primera and otra.nombre is None


def main():
    fallos = 0
    for fps in (4, 6, 10, 25):
        si = simular(fps, hablando=True)
        no = simular(fps, hablando=False)
        # A un turno de voz se le asigna la cara que «habla» en al menos el 20 % de los cuadros
        ok = si >= 0.4 and no <= 0.05
        fallos += not ok
        print(f"{fps:>2} cuadros/s: hablando cuenta como habla {si:4.0%}, callado {no:4.0%}  {'OK' if ok else 'FALLA'}")
    ok = cambio_de_persona()
    fallos += not ok
    print(f"Otra persona en el mismo lugar empieza sin nombre: {'OK' if ok else 'FALLA'}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
