"""Revisa el estado de grabaciones/sesion<N>: quién está completo, quién le falta,
y qué carpetas podrían ser el mismo estudiante escrito de formas distintas.

Uso:
    python auditar_grabaciones.py --sesion 1
"""

import argparse
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

BASE_DIR = Path(__file__).resolve().parent
ARCHIVOS_ESPERADOS = (
    [f"presente_{i:02d}.wav" for i in range(1, 9)]
    + [f"frase_{i:02d}.wav" for i in range(1, 3)]
    + [f"nombre_{i:02d}.wav" for i in range(1, 3)]
)


def auditar(sesion: int) -> None:
    carpeta_sesion = BASE_DIR / "grabaciones" / f"sesion{sesion}"
    if not carpeta_sesion.exists():
        print(f"No existe {carpeta_sesion}")
        return

    filas = []
    for carpeta in sorted(carpeta_sesion.iterdir()):
        if not carpeta.is_dir():
            continue
        wavs = sorted(p.name for p in carpeta.glob("*.wav"))
        meta_path = carpeta / "metadatos.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        descartadas = list((carpeta / "descartadas").glob("*.wav")) if (carpeta / "descartadas").exists() else []
        filas.append(
            {
                "slug": carpeta.name,
                "nombre_original": meta.get("nombre_original", "(sin metadatos)"),
                "cantidad": len(wavs),
                "completo": sorted(wavs) == sorted(ARCHIVOS_ESPERADOS),
                "consentimiento": bool(meta.get("consentimiento", {}).get("aceptado")),
                "descartadas": len(descartadas),
            }
        )

    completos = [f for f in filas if f["completo"]]
    incompletos = [f for f in filas if not f["completo"]]

    print(f"Sesión {sesion}: {len(filas)} carpetas en total\n")

    print(f"=== COMPLETOS (12/12): {len(completos)} ===")
    for f in completos:
        extra = f" (con {f['descartadas']} toma(s) repetida(s) en descartadas/)" if f["descartadas"] else ""
        print(f"  {f['slug']:45s} {f['nombre_original']!r}{extra}")

    print(f"\n=== INCOMPLETOS: {len(incompletos)} (necesitan volver a grabar lo que falta) ===")
    for f in incompletos:
        print(f"  {f['slug']:45s} {f['cantidad']:2d}/12  {f['nombre_original']!r}  consentimiento={f['consentimiento']}")

    print("\n=== POSIBLES NOMBRES DUPLICADOS (mismo estudiante escrito distinto) ===")
    palabras_por_slug = {f["slug"]: set(f["slug"].split("_")) for f in filas}
    slugs = list(palabras_por_slug.keys())
    alguno = False
    for i, a in enumerate(slugs):
        for b in slugs[i + 1 :]:
            comunes = palabras_por_slug[a] & palabras_por_slug[b]
            if len(comunes) >= 2:
                alguno = True
                print(f"  {a}  <->  {b}   (palabras en común: {sorted(comunes)})")
    if not alguno:
        print("  (ninguno detectado)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sesion", type=int, default=1)
    args = parser.parse_args()
    auditar(args.sesion)
