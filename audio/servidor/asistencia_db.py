"""Guarda cada sesión de asistencia en SQLite y la exporta a CSV al
cerrarla (sección 8.5 de contexto_sistema_asistencia.md: "La sesión se
guarda en una base de datos local (SQLite) y, al cerrar, como archivo
CSV"). Solo esto: ni el modelo de voz ni la regla de decisión viven aquí."""

from __future__ import annotations

import csv
import sqlite3
import time
from pathlib import Path

import pandas as pd

RAIZ_SERVIDOR = Path(__file__).resolve().parent
RUTA_DB = RAIZ_SERVIDOR / "asistencia.db"
CARPETA_CSV = RAIZ_SERVIDOR / "salidas_asistencia"


def _conectar() -> sqlite3.Connection:
    conexion = sqlite3.connect(RUTA_DB)
    conexion.execute(
        "CREATE TABLE IF NOT EXISTS sesiones (id INTEGER PRIMARY KEY AUTOINCREMENT, inicio_ts REAL, fin_ts REAL)"
    )
    conexion.execute(
        "CREATE TABLE IF NOT EXISTS marcas (sesion_id INTEGER, estudiante_id TEXT, apellidos TEXT, nombres TEXT, "
        "estado TEXT, hora_marca_s REAL)"
    )
    return conexion


def guardar_sesion(
    inicio_ts: float,
    fin_ts: float,
    estado_por_estudiante: dict[str, str],
    hora_marca: dict[str, float],
    estudiantes_df: pd.DataFrame | None,
) -> Path:
    """Inserta la sesión y sus marcas en `asistencia.db`, y además exporta
    las mismas filas a un CSV nuevo en `salidas_asistencia/`. Devuelve la
    ruta de ese CSV."""
    nombres_por_id: dict[str, tuple[str, str]] = {}
    if estudiantes_df is not None:
        for _, fila in estudiantes_df.iterrows():
            nombres_por_id[fila["id"]] = (str(fila.get("apellidos", "")), str(fila.get("nombres", "")))

    conexion = _conectar()
    cursor = conexion.execute("INSERT INTO sesiones (inicio_ts, fin_ts) VALUES (?, ?)", (inicio_ts, fin_ts))
    sesion_id = cursor.lastrowid

    filas_csv = []
    for estudiante_id, estado_valor in estado_por_estudiante.items():
        apellidos, nombres = nombres_por_id.get(estudiante_id, ("", ""))
        hora = hora_marca.get(estudiante_id)
        conexion.execute(
            "INSERT INTO marcas (sesion_id, estudiante_id, apellidos, nombres, estado, hora_marca_s) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (sesion_id, estudiante_id, apellidos, nombres, estado_valor, hora),
        )
        filas_csv.append(
            {"id": estudiante_id, "apellidos": apellidos, "nombres": nombres, "estado": estado_valor, "hora_marca_s": hora}
        )
    conexion.commit()
    conexion.close()

    CARPETA_CSV.mkdir(parents=True, exist_ok=True)
    marca_tiempo = time.strftime("%Y%m%d_%H%M%S", time.localtime(fin_ts))
    ruta_csv = CARPETA_CSV / f"asistencia_{marca_tiempo}.csv"
    with open(ruta_csv, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=["id", "apellidos", "nombres", "estado", "hora_marca_s"])
        escritor.writeheader()
        escritor.writerows(filas_csv)
    return ruta_csv
