"""Manifiesto de audios, partición entrenamiento/validación y comparación
con la lista oficial del salón."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

PATRON_ARCHIVO = re.compile(r"^(presente|frase|nombre)_(\d+)\.wav$", re.IGNORECASE)
ARCHIVOS_ESPERADOS_POR_TIPO = {"presente": 8, "frase": 2, "nombre": 2}


def normalizar_texto(texto: str) -> str:
    texto = texto.strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9]+", "_", texto)
    return re.sub(r"_+", "_", texto).strip("_")


def leer_metadatos(carpeta: Path) -> dict:
    ruta = carpeta / "metadatos.json"
    if not ruta.exists():
        return {}
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def construir_manifiesto(carpeta_sesion: Path, sesion: str) -> pd.DataFrame:
    """Recorre datos/grabaciones/<sesion>/<estudiante>/*.wav (ignorando
    'descartadas/') y arma una tabla: ruta, sesion, estudiante, tipo, indice,
    dispositivo."""
    filas = []
    if not carpeta_sesion.exists():
        return pd.DataFrame(columns=["ruta", "sesion", "estudiante", "tipo", "indice", "dispositivo"])
    for carpeta in sorted(p for p in carpeta_sesion.iterdir() if p.is_dir()):
        meta = leer_metadatos(carpeta)
        dispositivo = (meta.get("dispositivo") or {}).get("deviceId", "desconocido")
        for wav in sorted(carpeta.glob("*.wav")):
            coincidencia = PATRON_ARCHIVO.match(wav.name)
            if not coincidencia:
                continue
            tipo, indice = coincidencia.group(1).lower(), int(coincidencia.group(2))
            filas.append(
                {
                    "ruta": str(wav),
                    "sesion": sesion,
                    "estudiante": carpeta.name,
                    "tipo": tipo,
                    "indice": indice,
                    "dispositivo": dispositivo or "desconocido",
                }
            )
    return pd.DataFrame(filas, columns=["ruta", "sesion", "estudiante", "tipo", "indice", "dispositivo"])


def particion_entrenamiento_validacion(
    manifiesto: pd.DataFrame, clips_por_estudiante: int, semilla: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Por estudiante, reserva `clips_por_estudiante` tomas de 'presente' al
    azar para validación; el resto es entrenamiento. Si un estudiante tiene
    muy pocas tomas (menos de 4 más las reservadas), no se reserva ninguna."""
    rng = np.random.default_rng(semilla)
    avisos = []
    filas_entrenamiento = []
    filas_validacion = []
    columnas = manifiesto.columns
    for estudiante, grupo in manifiesto.groupby("estudiante"):
        presente = grupo[grupo["tipo"] == "presente"]
        otros = grupo[grupo["tipo"] != "presente"]
        if len(presente) < clips_por_estudiante + 4:
            if len(presente) > 0:
                avisos.append(
                    f"'{estudiante}' tiene pocas tomas de 'presente' ({len(presente)}); "
                    "no se reservó ninguna para validación."
                )
            filas_entrenamiento.append(grupo)
            continue
        indices = presente.index.to_numpy().copy()
        rng.shuffle(indices)
        indices_validacion = indices[:clips_por_estudiante]
        indices_entrenamiento = indices[clips_por_estudiante:]
        filas_validacion.append(presente.loc[indices_validacion])
        filas_entrenamiento.append(presente.loc[indices_entrenamiento])
        filas_entrenamiento.append(otros)
    entrenamiento = (
        pd.concat(filas_entrenamiento, ignore_index=True) if filas_entrenamiento else pd.DataFrame(columns=columnas)
    )
    validacion = (
        pd.concat(filas_validacion, ignore_index=True) if filas_validacion else pd.DataFrame(columns=columnas)
    )
    return entrenamiento, validacion, avisos


def cargar_lista_desconocidos(carpeta: Path) -> list[str]:
    if not carpeta.exists():
        return []
    return [str(p) for p in sorted(carpeta.glob("*.wav"))]


def leer_estudiantes_csv(ruta: Path) -> pd.DataFrame:
    if not ruta.exists():
        return pd.DataFrame(columns=["id", "apellidos", "nombres", "apellido1", "apellido2"])
    return pd.read_csv(ruta, encoding="utf-8-sig")


def construir_mapa_oficial_a_carpeta(estudiantes: pd.DataFrame, carpetas_grabadas: list[str]) -> dict[str, str]:
    """Mapeo id_oficial -> carpeta real de grabaciones. El id oficial va en
    orden apellidos_nombres; la carpeta usa el orden que cada estudiante
    escribió libremente, así que casi nunca coinciden como texto exacto. Se
    usa la comparación por palabras en común (ver comparar_con_lista_oficial)
    y se toma la primera coincidencia posible cuando hay más de una. Los id
    sin ninguna carpeta relacionada no aparecen en el mapa (quedan como
    'sin huella')."""
    comparacion = comparar_con_lista_oficial(carpetas_grabadas, estudiantes)
    mapa = {id_: id_ for id_ in comparacion["coincidencias_exactas"]}
    for id_, posibles in comparacion["posibles_coincidencias"].items():
        mapa[id_] = posibles[0]
    return mapa


def comparar_con_lista_oficial(carpetas_grabadas: list[str], estudiantes: pd.DataFrame) -> dict:
    """Compara los `id` oficiales con las carpetas que generó la página de
    enrolamiento. La comparación exacta casi nunca coincide porque la página
    deja escribir el nombre en cualquier orden (nombres primero o apellidos
    primero); por eso se usa también una coincidencia por palabras en común
    antes de declarar a alguien sin huella de voz."""
    ids_oficiales = set(estudiantes["id"]) if "id" in estudiantes.columns else set()
    carpetas = set(carpetas_grabadas)

    palabras_por_id = {id_: set(id_.split("_")) for id_ in ids_oficiales}
    palabras_por_carpeta = {c: set(c.split("_")) for c in carpetas}

    coincidencias_exactas = ids_oficiales & carpetas
    sin_carpeta = []
    posibles_coincidencias = {}
    for id_ in ids_oficiales - coincidencias_exactas:
        palabras_id = palabras_por_id[id_]
        candidatos = []
        for carpeta in carpetas - coincidencias_exactas:
            palabras_carpeta = palabras_por_carpeta[carpeta]
            comunes = palabras_id & palabras_carpeta
            if len(comunes) >= 2:
                candidatos.append((carpeta, len(comunes)))
        if candidatos:
            candidatos.sort(key=lambda par: par[1], reverse=True)
            posibles_coincidencias[id_] = [c for c, _ in candidatos]
        else:
            sin_carpeta.append(id_)

    carpetas_usadas_como_posible = {c for lista in posibles_coincidencias.values() for c in lista}
    carpetas_sin_relacion = sorted(carpetas - coincidencias_exactas - carpetas_usadas_como_posible)

    return {
        "coincidencias_exactas": sorted(coincidencias_exactas),
        "posibles_coincidencias": posibles_coincidencias,
        "sin_carpeta_ni_coincidencia": sorted(sin_carpeta),
        "carpetas_sin_relacion_con_la_lista": carpetas_sin_relacion,
    }
