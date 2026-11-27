"""Saca de grabaciones/sesion<N>/ las carpetas que NO están completas (12/12),
para que el set usado en el entrenamiento solo tenga datos limpios y comparables
entre estudiantes. No borra nada: las mueve a sesion<N>_excluidos/ y deja un
registro de por qué se excluyó cada una.

Uso:
    python limpiar_incompletos.py --sesion 1
    python limpiar_incompletos.py --sesion 1 --aplicar   (sin --aplicar solo muestra qué haría)
"""

import argparse
import json
import shutil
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


def razon(cantidad: int, nombre_original: str) -> str:
    if cantidad == 0:
        return f"'{nombre_original}' aceptó el consentimiento pero no quedó ninguna grabación."
    return f"'{nombre_original}' solo tiene {cantidad} de 12 tomas."


def main(sesion: int, aplicar: bool) -> None:
    carpeta_sesion = BASE_DIR / "grabaciones" / f"sesion{sesion}"
    carpeta_excluidos = BASE_DIR / "grabaciones" / f"sesion{sesion}_excluidos"

    if not carpeta_sesion.exists():
        print(f"No existe {carpeta_sesion}")
        return

    movidas = []
    for carpeta in sorted(carpeta_sesion.iterdir()):
        if not carpeta.is_dir():
            continue
        wavs = sorted(p.name for p in carpeta.glob("*.wav"))
        if sorted(wavs) == sorted(ARCHIVOS_ESPERADOS):
            continue  # está completa, se queda

        meta_path = carpeta / "metadatos.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        nombre_original = meta.get("nombre_original", carpeta.name)
        motivo = razon(len(wavs), nombre_original)
        movidas.append((carpeta.name, len(wavs), motivo))

        if aplicar:
            carpeta_excluidos.mkdir(parents=True, exist_ok=True)
            shutil.move(str(carpeta), str(carpeta_excluidos / carpeta.name))

    if not movidas:
        print(f"Sesión {sesion}: no hay carpetas incompletas, no hay nada que mover.")
        return

    verbo = "Movidas" if aplicar else "Se moverían (usa --aplicar para hacerlo de verdad)"
    print(f"{verbo} {len(movidas)} carpeta(s) de {carpeta_sesion.name} a {carpeta_excluidos.name}/:\n")
    for nombre, cantidad, motivo in movidas:
        print(f"  - {nombre} ({cantidad}/12): {motivo}")

    if aplicar:
        registro = carpeta_excluidos / "motivos.json"
        registro.write_text(
            json.dumps(
                {nombre: {"cantidad": cantidad, "motivo": motivo} for nombre, cantidad, motivo in movidas},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nRegistro guardado en {registro}")
        print(
            "Si alguien completa sus 12 tomas más tarde, basta con mover su carpeta "
            f"de vuelta a {carpeta_sesion.name}/ (o que vuelva a entrar y grabe normal, "
            "ya que el sistema no sabrá que estuvo excluida)."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sesion", type=int, default=1)
    parser.add_argument("--aplicar", action="store_true", help="Sin esto, solo muestra qué haría (modo seguro).")
    args = parser.parse_args()
    main(args.sesion, args.aplicar)
