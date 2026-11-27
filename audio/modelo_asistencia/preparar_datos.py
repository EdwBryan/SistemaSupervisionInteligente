#!/usr/bin/env python3
"""Revisa las grabaciones antes de entrenar. No modifica ningún archivo original.

Uso:
    python preparar_datos.py
    python preparar_datos.py --sesion sesion2
    python preparar_datos.py --config otra_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asistencia import datos
from asistencia.audio import info_audio
from asistencia.config import cargar_config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

RANGOS_DURACION = {"presente": (0.4, 4.0), "frase": (2.0, 10.0), "nombre": (1.0, 6.0)}


def revisar_tomas_por_estudiante(manifiesto: pd.DataFrame) -> list[str]:
    lineas = []
    for estudiante, grupo in manifiesto.groupby("estudiante"):
        conteos = grupo["tipo"].value_counts().to_dict()
        faltantes = []
        for tipo, esperado in datos.ARCHIVOS_ESPERADOS_POR_TIPO.items():
            tenido = conteos.get(tipo, 0)
            if tenido < esperado:
                faltantes.append(f"{tipo}: {tenido}/{esperado}")
        total = len(grupo)
        if faltantes:
            lineas.append(f"  INCOMPLETO  {estudiante:45s} {total:2d}/12 tomas  (faltan: {', '.join(faltantes)})")
        else:
            lineas.append(f"  completo    {estudiante:45s} {total:2d}/12 tomas")
    return sorted(lineas)


def revisar_calidad_audio(manifiesto: pd.DataFrame) -> dict:
    problemas_frecuencia = []
    problemas_duracion = []
    problemas_volumen = []
    dispositivos_por_estudiante: dict[str, set] = {}

    for _, fila in manifiesto.iterrows():
        info = info_audio(Path(fila["ruta"]))
        nombre_archivo = f"{fila['estudiante']}/{Path(fila['ruta']).name}"

        if info["frecuencia_hz"] != 16000 or info["canales"] != 1:
            problemas_frecuencia.append(
                f"  {nombre_archivo}: {info['frecuencia_hz']} Hz, {info['canales']} canal(es) (se convertirá a 16000 Hz mono)"
            )

        minimo, maximo = RANGOS_DURACION.get(fila["tipo"], (0.0, 999.0))
        if not (minimo <= info["duracion_s"] <= maximo):
            problemas_duracion.append(
                f"  {nombre_archivo}: {info['duracion_s']:.2f} s (se esperaba entre {minimo} y {maximo} s)"
            )

        if info["nivel_db"] < -45:
            problemas_volumen.append(f"  {nombre_archivo}: volumen muy bajo ({info['nivel_db']:.1f} dB)")
        elif info["proporcion_saturada"] > 0.01:
            problemas_volumen.append(
                f"  {nombre_archivo}: {info['proporcion_saturada']:.1%} de muestras saturadas"
            )

        dispositivos_por_estudiante.setdefault(fila["estudiante"], set()).add(fila["dispositivo"])

    avisos_dispositivo = [
        f"  {estudiante}: grabó con {len(dispositivos)} dispositivos distintos ({', '.join(sorted(dispositivos))})"
        for estudiante, dispositivos in dispositivos_por_estudiante.items()
        if len(dispositivos) > 1
    ]

    return {
        "frecuencia": problemas_frecuencia,
        "duracion": problemas_duracion,
        "volumen": problemas_volumen,
        "dispositivo": avisos_dispositivo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--sesion", default=None, help="Por defecto revisa la sesión de entrenamiento y, si existe, la de prueba.")
    args = parser.parse_args()

    config = cargar_config(args.config)
    carpeta_grabaciones = config.ruta("rutas", "grabaciones")
    carpeta_salidas = config.ruta("rutas", "salidas")
    carpeta_salidas.mkdir(parents=True, exist_ok=True)

    sesiones = [args.sesion] if args.sesion else [
        config.get("rutas", "sesion_entrenamiento", default="sesion1"),
        config.get("rutas", "sesion_prueba", default="sesion2"),
    ]

    lineas_reporte = []

    def agregar(linea: str = "") -> None:
        lineas_reporte.append(linea)
        print(linea)

    agregar("=" * 70)
    agregar("REPORTE DE DATOS")
    agregar("=" * 70)

    for sesion in sesiones:
        carpeta_sesion = carpeta_grabaciones / sesion
        if not carpeta_sesion.exists():
            agregar(f"\nSesión '{sesion}': no existe la carpeta {carpeta_sesion} (se omite).")
            continue

        manifiesto = datos.construir_manifiesto(carpeta_sesion, sesion)
        ruta_manifiesto = carpeta_salidas / f"manifiesto_{sesion}.csv"
        manifiesto.to_csv(ruta_manifiesto, index=False, encoding="utf-8")

        agregar(f"\n--- Sesión '{sesion}' ---")
        if manifiesto.empty:
            agregar("  No hay audios válidos en esta sesión.")
            continue

        n_estudiantes = manifiesto["estudiante"].nunique()
        n_audios = len(manifiesto)
        agregar(f"Estudiantes con al menos una grabación: {n_estudiantes}")
        agregar(f"Total de audios encontrados: {n_audios}")
        agregar(f"Manifiesto guardado en: {ruta_manifiesto}")

        agregar("\nTomas por estudiante:")
        for linea in revisar_tomas_por_estudiante(manifiesto):
            agregar(linea)

        agregar("\nRevisando calidad de audio (frecuencia, duración, volumen)...")
        problemas = revisar_calidad_audio(manifiesto)

        agregar(f"\nAudios con frecuencia distinta de 16 kHz o más de un canal ({len(problemas['frecuencia'])}):")
        for linea in problemas["frecuencia"] or ["  (ninguno)"]:
            agregar(linea)

        agregar(f"\nAudios con duración fuera de rango ({len(problemas['duracion'])}):")
        for linea in problemas["duracion"] or ["  (ninguno)"]:
            agregar(linea)

        agregar(f"\nAudios con volumen muy bajo o saturado ({len(problemas['volumen'])}):")
        for linea in problemas["volumen"] or ["  (ninguno)"]:
            agregar(linea)

        agregar(f"\nEstudiantes que grabaron con más de un dispositivo ({len(problemas['dispositivo'])}):")
        for linea in problemas["dispositivo"] or ["  (ninguno)"]:
            agregar(linea)

        if sesion == sesiones[0]:
            ruta_csv_estudiantes = carpeta_grabaciones.parent / "estudiantes.csv"
            estudiantes = datos.leer_estudiantes_csv(ruta_csv_estudiantes)
            if estudiantes.empty:
                agregar(f"\nNo se encontró la lista oficial del salón en {ruta_csv_estudiantes}.")
            else:
                comparacion = datos.comparar_con_lista_oficial(
                    manifiesto["estudiante"].unique().tolist(), estudiantes
                )
                agregar(f"\n--- Comparación con la lista oficial ({len(estudiantes)} estudiantes) ---")
                agregar(f"Coinciden exactamente ({len(comparacion['coincidencias_exactas'])}):")
                for id_ in comparacion["coincidencias_exactas"]:
                    agregar(f"  {id_}")

                agregar(
                    f"\nProbablemente ya grabaron, pero con el nombre en otro orden o con alguna "
                    f"diferencia ({len(comparacion['posibles_coincidencias'])}):"
                )
                for id_, carpetas_posibles in comparacion["posibles_coincidencias"].items():
                    agregar(f"  {id_}  <-- posible coincidencia con: {', '.join(carpetas_posibles)}")

                agregar(
                    f"\nEstudiantes de la lista SIN ninguna grabación encontrada, ni exacta ni "
                    f"parecida ({len(comparacion['sin_carpeta_ni_coincidencia'])}):"
                )
                for id_ in comparacion["sin_carpeta_ni_coincidencia"] or ["  (ninguno)"]:
                    agregar(f"  {id_}" if id_ != "  (ninguno)" else id_)

                agregar(
                    f"\nCarpetas grabadas que no se relacionan con nadie de la lista, probable "
                    f"error al escribir el nombre ({len(comparacion['carpetas_sin_relacion_con_la_lista'])}):"
                )
                for carpeta in comparacion["carpetas_sin_relacion_con_la_lista"] or ["  (ninguna)"]:
                    agregar(f"  {carpeta}" if carpeta != "  (ninguna)" else carpeta)

    ruta_reporte = carpeta_salidas / "reporte_datos.txt"
    ruta_reporte.write_text("\n".join(lineas_reporte), encoding="utf-8")
    print(f"\nReporte completo guardado en: {ruta_reporte}")


if __name__ == "__main__":
    main()
