#!/usr/bin/env python3
"""Prueba de humo: ejecuta toda la cadena (generar datos sintéticos, preparar,
entrenar, calibrar, evaluar por sesión, segmentar la asistencia, evaluar con
CSV y predecir) en una carpeta temporal, con el extractor 'mfcc' para no
descargar nada. Termina con un mensaje claro de éxito o fallo.

Uso:
    python pruebas/probar_todo.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def ejecutar(descripcion: str, args: list[str]) -> bool:
    print(f"\n--- {descripcion} ---")
    resultado = subprocess.run([sys.executable, *args], cwd=str(RAIZ_PROYECTO), capture_output=True, text=True)
    if resultado.returncode != 0:
        print(f"FALLÓ (código {resultado.returncode})")
        print(resultado.stdout[-3000:])
        print(resultado.stderr[-3000:])
        return False
    print("OK")
    print(resultado.stdout[-800:])
    return True


def main() -> None:
    carpeta_temp = Path(tempfile.mkdtemp(prefix="prueba_modelo_asistencia_"))
    carpeta_datos = carpeta_temp / "datos"
    carpeta_salidas = carpeta_temp / "salidas"

    config = {
        "semilla": 42,
        "audio": {
            "frecuencia_hz": 16000,
            "recortar_silencio": True,
            "margen_s": 0.3,
            "umbral_silencio_db": 35,
            "largo_minimo_s": 0.5,
        },
        "rutas": {
            "grabaciones": str(carpeta_datos / "grabaciones"),
            "sesion_entrenamiento": "sesion1",
            "sesion_prueba": "sesion2",
            "desconocidos": str(carpeta_datos / "desconocidos"),
            "ruido_aula": str(carpeta_datos / "ruido_aula"),
            "salidas": str(carpeta_salidas),
        },
        "embeddings": {"backend": "mfcc", "dispositivo": "cpu"},
        "aumento": {
            "copias_por_audio": 1,
            "ganancia_db": [-6, 6],
            "prob_reverberacion": 0.3,
            "rt60_s": [0.2, 0.5],
            "prob_filtro_dispositivo": 0.3,
            "prob_ruido": 0.5,
            "snr_ruido_db": [10, 25],
            "prob_voces_fondo": 0.3,
            "snr_voces_db": [10, 20],
            "voces_fondo": [2, 3],
        },
        "clasificador": {"tipo": "logreg"},
        "validacion": {"clips_por_estudiante": 2},
        "decision": {"falsos_aceptados_max": 0.05, "min_desconocidos": 10, "margen_candidatos": 0.1},
    }
    ruta_config = carpeta_temp / "config.yaml"
    ruta_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    pasos_ok = True

    pasos_ok &= ejecutar(
        "Generando voces sintéticas",
        ["pruebas/generar_voces_sinteticas.py", "--salida", str(carpeta_datos), "--estudiantes", "20"],
    )

    pasos_ok &= ejecutar("preparar_datos.py", ["preparar_datos.py", "--config", str(ruta_config)])

    pasos_ok &= ejecutar(
        "entrenar.py", ["entrenar.py", "--config", str(ruta_config), "--backend", "mfcc", "--copias", "1"]
    )

    pasos_ok &= ejecutar("calibrar.py --sesion sesion2", ["calibrar.py", "--config", str(ruta_config), "--sesion", "sesion2"])

    pasos_ok &= ejecutar(
        "evaluar.py --sesion sesion2", ["evaluar.py", "--config", str(ruta_config), "--sesion", "sesion2"]
    )

    ruta_audio_asistencia = carpeta_datos / "prueba_aula" / "asistencia.wav"
    carpeta_segmentos = carpeta_temp / "segmentos"
    pasos_ok &= ejecutar(
        "segmentar_asistencia.py",
        [
            "segmentar_asistencia.py",
            str(ruta_audio_asistencia),
            "--config",
            str(ruta_config),
            "--salida",
            str(carpeta_segmentos),
        ],
    )

    ruta_plantilla = carpeta_segmentos / "verdad_plantilla.csv"
    if ruta_plantilla.exists():
        plantilla = pd.read_csv(ruta_plantilla)
        plantilla["estudiante_verdad"] = "ninguno"
        ruta_verdad = carpeta_segmentos / "verdad_completa.csv"
        plantilla["archivo"] = plantilla["archivo"].apply(lambda nombre: str(carpeta_segmentos / nombre))
        plantilla.to_csv(ruta_verdad, index=False, encoding="utf-8")
        pasos_ok &= ejecutar(
            "evaluar.py --csv", ["evaluar.py", "--config", str(ruta_config), "--csv", str(ruta_verdad)]
        )
    else:
        print("\nFALLÓ: segmentar_asistencia.py no generó verdad_plantilla.csv")
        pasos_ok = False

    ruta_audio_prueba = carpeta_datos / "grabaciones" / "sesion1" / "estudiante_sintetico_00" / "presente_01.wav"
    pasos_ok &= ejecutar(
        "predecir.py", ["predecir.py", str(ruta_audio_prueba), "--config", str(ruta_config)]
    )

    print("\n" + "=" * 60)
    if pasos_ok:
        print("ÉXITO: toda la cadena corrió sin errores.")
    else:
        print("FALLÓ: revisa los pasos marcados arriba.")
    print("=" * 60)

    shutil.rmtree(carpeta_temp, ignore_errors=True)
    sys.exit(0 if pasos_ok else 1)


if __name__ == "__main__":
    main()
