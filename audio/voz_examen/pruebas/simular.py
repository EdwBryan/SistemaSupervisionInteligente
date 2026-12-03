"""Corre el supervisor de audio sin cámara: un WAV hace de micrófono y las detecciones de video
son falsas (una persona siempre; un celular durante la parte «con telefono» del guion).

    AUDIO_ARCHIVO=prueba.wav python -m audio.voz_examen.pruebas.simular prueba.json [panel.png]
"""

import json
import sys
import time

import cv2
import numpy as np

from .. import SupervisorAudio


def main():
    marcas = json.loads(open(sys.argv[1]).read())
    tel = next((v for k, v in marcas.items() if "telefono" in k), (-1, -1))
    fin = max(b for _, b in marcas.values())
    a = SupervisorAudio()
    assert a.activo, a.estado_texto
    ultimo = None
    while a.captura._t0 is None:
        time.sleep(0.01)
    while True:
        rel = time.time() - a.captura._t0
        frame = np.zeros((480, 640, 3), np.uint8)
        det = [{"clase": "persona", "confianza": .9, "x1": 200, "y1": 100, "x2": 440, "y2": 470}]
        if tel[0] <= rel <= tel[1]:
            det.append({"clase": "telefono", "confianza": .8, "x1": 300, "y1": 300, "x2": 360, "y2": 400})
        for tipo, detalle, _ in a.actualizar(frame, det):
            print(f"  [{rel:5.1f} s] alerta: {tipo} ({detalle})")
        ultimo = a.dibujar(frame)
        if rel > fin + 2 and a.listo and a.captura.turnos.empty() and not a._ocupado:
            break
        time.sleep(1 / 15)
    if len(sys.argv) > 2:
        cv2.imwrite(sys.argv[2], ultimo)
    a.cerrar()


if __name__ == "__main__":
    main()
