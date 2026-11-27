"""Métricas de evaluación a partir de una tabla con: verdad, estudiante
marcado y decisión, una fila por audio."""

from __future__ import annotations

import pandas as pd


def _preparar(tabla: pd.DataFrame) -> pd.DataFrame:
    tabla = tabla.copy()
    tabla["verdad"] = tabla["verdad"].fillna("")
    tabla["estudiante_marcado"] = tabla["estudiante_marcado"].fillna("")
    return tabla


def calcular_metricas(tabla: pd.DataFrame) -> dict:
    tabla = _preparar(tabla)
    inscritos = tabla[tabla["verdad"] != ""]
    total_inscritos = len(inscritos)

    correctos = (
        (inscritos["estudiante_marcado"] == inscritos["verdad"])
        & inscritos["decision"].isin(["presente", "otro_estudiante"])
    ).sum()
    exactitud = correctos / total_inscritos if total_inscritos else 0.0

    marco_a_alguien = tabla["decision"].isin(["presente", "otro_estudiante"])
    marco_incorrecto = marco_a_alguien & (tabla["estudiante_marcado"] != tabla["verdad"])
    falsos_aceptados = marco_incorrecto.sum() / len(tabla) if len(tabla) else 0.0

    falsos_rechazados = (
        (inscritos["decision"] == "desconocido").sum() / total_inscritos if total_inscritos else 0.0
    )

    repeticiones = (tabla["decision"] == "repetir").sum() / len(tabla) if len(tabla) else 0.0

    return {
        "exactitud_identificacion": float(exactitud),
        "falsos_aceptados": float(falsos_aceptados),
        "falsos_rechazados": float(falsos_rechazados),
        "repeticiones_pedidas": float(repeticiones),
        "total_audios": int(len(tabla)),
        "total_inscritos": int(total_inscritos),
    }


def matriz_confusion(tabla: pd.DataFrame) -> pd.DataFrame:
    tabla = _preparar(tabla)
    verdad = tabla["verdad"].replace("", "(no_inscrito)")
    marcado = tabla["estudiante_marcado"].replace("", "(sin_marca)")
    return pd.crosstab(verdad, marcado)


def exactitud_por_estudiante(tabla: pd.DataFrame) -> pd.DataFrame:
    tabla = _preparar(tabla)
    inscritos = tabla[tabla["verdad"] != ""]
    filas = []
    for estudiante, grupo in inscritos.groupby("verdad"):
        correctos = (
            (grupo["estudiante_marcado"] == estudiante) & grupo["decision"].isin(["presente", "otro_estudiante"])
        ).sum()
        filas.append(
            {
                "estudiante": estudiante,
                "total": len(grupo),
                "correctos": int(correctos),
                "exactitud": correctos / len(grupo) if len(grupo) else 0.0,
            }
        )
    if not filas:
        return pd.DataFrame(columns=["estudiante", "total", "correctos", "exactitud"])
    return pd.DataFrame(filas).sort_values("exactitud").reset_index(drop=True)


def desglose_por_grupo(tabla: pd.DataFrame, columna: str) -> pd.DataFrame:
    if columna not in tabla.columns:
        return pd.DataFrame()
    filas = []
    for valor, grupo in tabla.groupby(columna):
        fila = calcular_metricas(grupo)
        fila[columna] = valor
        filas.append(fila)
    return pd.DataFrame(filas)
