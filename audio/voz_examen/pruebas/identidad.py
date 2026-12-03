"""Casos de identidad (asistencia y suplantación) con voces reales del registro y texto fijo.

    AUDIO_DATOS=<data de aula-voz> python -m audio.voz_examen.pruebas.identidad <carpeta_registro>

Toma a dos alumnos del registro que tengan huella (A y B) y, si existe docente.txt, al docente.
No lleva nombres en el código: las voces y la lista son datos personales y no se suben.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import config as C
from ..nombres import leer_alumnos
from ..supervisor import SupervisorAudio
from ..voces import Voces, huella


def leer(p):
    x, fs = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(1)
    return np.interp(np.arange(0, len(x), fs / 16000), np.arange(len(x)), x).astype(np.float32)


def tomas(reg: Path, codigo: str) -> list[Path]:
    for d in sorted(reg.iterdir()):
        meta = d / "metadata.json"
        if meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("codigo") == codigo:
            return sorted(d.glob("*.wav"))
    return []


def main():
    reg = Path(sys.argv[1])
    alumnos = leer_alumnos(C.ALUMNOS_CSV)
    lista = {a["codigo"]: a for a in alumnos}
    guardadas = Voces.cargar()
    docente = C.DOCENTE_TXT.read_text(encoding="utf-8").strip() if C.DOCENTE_TXT.exists() else None
    elegibles = [c for c in guardadas.codigos if c in lista and c != docente and len(tomas(reg, c)) >= 2]
    a, b = elegibles[:2]
    A, A2 = huella(leer(tomas(reg, a)[0])), huella(leer(tomas(reg, a)[1]))
    B = huella(leer(tomas(reg, b)[0]))

    def sup(con_huellas, con_docente=False):
        s = SupervisorAudio.__new__(SupervisorAudio)
        s.voces = Voces.cargar() if con_huellas else Voces()
        s.docente = docente if con_docente else None
        s.alumnos = alumnos
        return s

    def dice(codigo=None, presente=True):
        return {"texto": "x", "presente": presente, "nombres": [(lista[codigo], 100)] if codigo else []}

    fallos = 0

    def caso(titulo, s, v, txt, codigo, asistencia, alertas):
        nonlocal fallos
        q, como, al = s._identidad(v, txt)
        if q["codigo"] is None:
            q["codigo"], q["nombre"] = s.voces.nueva_anonima()
        s.voces.sumar(q["codigo"], q["nombre"], v)
        got = (q["codigo"] if codigo != "voz_*" or not q["codigo"].startswith("voz_") else "voz_*",
               bool(como), [t for t, _ in al])
        ok = got == (codigo, asistencia, alertas)
        fallos += not ok
        print(f"{'OK ' if ok else 'MAL'} {titulo:44s} -> quien={'A' if q['codigo'] == a else 'B' if q['codigo'] == b else q['codigo']}"
              f" sim={q['similitud']} asistencia={como} alertas={got[2]}")

    print("== con huellas guardadas")
    s = sup(True)
    caso("A dice su nombre y presente", s, A, dice(a), a, True, [])
    caso("B dice el nombre de A", s, B, dice(a), b, False, ["suplantacion"])
    caso("B habla sin decir nombre", s, B, dice(None, False), b, False, [])
    if docente and tomas(reg, docente):
        s = sup(True, con_docente=True)
        caso("el docente llama a A", s, huella(leer(tomas(reg, docente)[0])), dice(a, False), docente, False, [])
    print("== sin huellas guardadas")
    s = sup(False)
    caso("voz anonima (A) habla", s, A2, dice(None, False), "voz_*", False, [])
    caso("la misma voz dice el nombre de A", s, A, dice(a), a, True, [])
    caso("B dice el nombre de A", s, B, dice(a), "voz_*", False, ["suplantacion"])
    caso("B dice su propio nombre", s, B, dice(b), b, True, [])
    print("todo bien" if not fallos else f"{fallos} casos mal")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
