"""Arma un WAV de prueba con voces del registro (aula-voz) y anota cuándo habla cada uno.

    python -m audio.voz_examen.pruebas.armar_audio <carpeta_registro> <salida.wav> [carpeta_A carpeta_B]

Guion: el alumno A dice su nombre y «presente», habla 4 s con un celular a la vista (la
simulación lo pone en la imagen) y luego habla otra persona (B) que no dio asistencia.
Guarda <salida>.json con los segundos de cada parte.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def leer(p):
    x, fs = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(1)
    return np.interp(np.arange(0, len(x), fs / 16000), np.arange(len(x)), x).astype(np.float32)


def main():
    reg, salida = Path(sys.argv[1]), Path(sys.argv[2])
    # Por defecto, los dos primeros alumnos del registro con tomas de nombre, presente y frases.
    completos = [d for d in sorted(reg.iterdir()) if (d / "toma_03_nombre_01.wav").exists()]
    a, b = (reg / sys.argv[3], reg / sys.argv[4]) if len(sys.argv) > 4 else completos[:2]
    sil = lambda s: np.zeros(int(s * 16000), np.float32)  # noqa: E731
    partes = [("silencio", sil(1.0)), ("A nombre", leer(a / "toma_03_nombre_01.wav")), ("pausa", sil(0.25)),
              ("A presente", leer(a / "toma_05_presente_01.wav")), ("silencio2", sil(2.5)),
              ("A habla con telefono", leer(a / "toma_01_frase_01.wav")), ("silencio3", sil(2.5)),
              ("B habla", leer(b / "toma_01_frase_01.wav")), ("pausa2", sil(0.3)),
              ("B sigue", leer(b / "toma_02_frase_02.wav")), ("silencio4", sil(3.0))]
    t, marcas = 0.0, {}
    for n, x in partes:
        marcas[n] = (round(t, 2), round(t + len(x) / 16000, 2))
        t += len(x) / 16000
    sf.write(salida, np.concatenate([x for _, x in partes]), 16000)
    salida.with_suffix(".json").write_text(json.dumps(marcas, indent=1))
    print(f"{salida} ({t:.1f} s)")


if __name__ == "__main__":
    main()
