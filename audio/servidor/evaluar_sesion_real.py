#!/usr/bin/env python3
"""Evalúa una sesión real grabada con el modo de grabación de sesión
(sección 12 de contexto_sistema_asistencia.md, Fase 7): compara lo que
marcó el sistema contra una verdad escrita a mano, y calcula las métricas
que pide esa sección — aciertos de extremo a extremo, apellidos del
profesor bien reconocidos, retraso entre la respuesta real y la marca, y el
desglose por zona del aula y por canal/celular.

Los audios de esta sesión NO se usan para entrenar ni calibrar (eso ya se
hizo con la sesión 1, Fase 1) — esta evaluación es solo para medir el
sistema completo en condiciones reales.

Uso:
    python servidor/evaluar_sesion_real.py servidor/grabaciones_sesion/20261020_080000 verdad.csv

El archivo de verdad es un CSV con una fila por cada cosa que realmente
pasó en el aula (escrito a mano, revisando la grabación o un video de
referencia):

    t_ms,tipo,estudiante,canal,zona
    1790000001000,llamado,torres_ruiz_angel_eduardo,laptop,
    1790000003200,respuesta,torres_ruiz_angel_eduardo,fondo,fila_2_izquierda

- tipo "llamado": en ese momento el profesor dijo el apellido de este
  estudiante (columna `estudiante` = id oficial al que se refería; qué
  tan bien el sistema entendió ese apellido ya es justo lo que se evalúa).
- tipo "respuesta": este estudiante respondió de verdad en ese momento,
  por el `canal` indicado (el celular o la laptop que lo captó) y, si se
  sabe, la `zona` del aula donde estaba sentado.

Cada fila de la verdad se empareja con el evento del sistema del mismo
tipo más cercano en el tiempo, dentro de --tolerancia-s segundos.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

TOLERANCIA_S_POR_DEFECTO = 5.0


def _cargar_eventos(carpeta: Path) -> list[dict]:
    ruta = carpeta / "eventos.jsonl"
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró {ruta} (¿esta carpeta viene de una sesión grabada?).")
    eventos = []
    with open(ruta, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                eventos.append(json.loads(linea))
    return eventos


def _emparejar(verdad: pd.DataFrame, eventos: list[dict], tipo_verdad: str, tipo_evento: str, tolerancia_s: float) -> list[dict | None]:
    """Para cada fila de `verdad` del `tipo_verdad` dado, busca el evento de
    `tipo_evento` más cercano en el tiempo (sin reusar el mismo evento dos
    veces). Devuelve una lista paralela a las filas de ese tipo."""
    candidatos = [e for e in eventos if e.get("tipo") == tipo_evento]
    usados: set[int] = set()
    resultado = []
    for _, fila in verdad[verdad["tipo"] == tipo_verdad].iterrows():
        mejor_i, mejor_delta = None, None
        for i, evento in enumerate(candidatos):
            if i in usados:
                continue
            delta = abs(evento["t"] - fila["t_ms"]) / 1000.0
            if delta <= tolerancia_s and (mejor_delta is None or delta < mejor_delta):
                mejor_i, mejor_delta = i, delta
        if mejor_i is not None:
            usados.add(mejor_i)
            resultado.append(candidatos[mejor_i])
        else:
            resultado.append(None)
    return resultado


def evaluar(carpeta: Path, ruta_verdad: Path, tolerancia_s: float) -> dict:
    eventos = _cargar_eventos(carpeta)
    verdad = pd.read_csv(ruta_verdad, encoding="utf-8-sig")
    verdad["zona"] = verdad.get("zona", pd.Series(dtype=str)).fillna("")

    verdad_llamados = verdad[verdad["tipo"] == "llamado"].reset_index(drop=True)
    emparejados_llamados = _emparejar(verdad, eventos, "llamado", "audio.llamado", tolerancia_s)
    llamados_bien = sum(
        1
        for fila, evento in zip(verdad_llamados.itertuples(), emparejados_llamados)
        if evento is not None and fila.estudiante in (evento.get("candidatos") or [])
    )

    verdad_respuestas = verdad[verdad["tipo"] == "respuesta"].reset_index(drop=True)
    emparejados_respuestas = _emparejar(verdad, eventos, "respuesta", "audio.asistencia", tolerancia_s)

    filas_detalle = []
    for fila, evento in zip(verdad_respuestas.itertuples(), emparejados_respuestas):
        correcto = (
            evento is not None
            and evento.get("decision") in ("presente", "otro_estudiante")
            and evento.get("estudiante") == fila.estudiante
        )
        retraso_s = (evento["t"] - fila.t_ms) / 1000.0 if evento is not None else None
        filas_detalle.append(
            {
                "estudiante": fila.estudiante,
                "canal": fila.canal,
                "zona": fila.zona,
                "correcto": correcto,
                "decision_sistema": evento.get("decision") if evento is not None else "sin_evento",
                "retraso_s": retraso_s,
            }
        )

    total_respuestas = len(filas_detalle)
    correctas = sum(1 for f in filas_detalle if f["correcto"])
    retrasos = [f["retraso_s"] for f in filas_detalle if f["retraso_s"] is not None]

    por_grupo: dict[str, dict] = {}
    for f in filas_detalle:
        clave = f["zona"] or f["canal"] or "(sin dato)"
        grupo = por_grupo.setdefault(clave, {"total": 0, "correctas": 0, "retrasos": []})
        grupo["total"] += 1
        grupo["correctas"] += 1 if f["correcto"] else 0
        if f["retraso_s"] is not None:
            grupo["retrasos"].append(f["retraso_s"])

    resumen_por_grupo = {
        clave: {
            "total": g["total"],
            "correctas": g["correctas"],
            "exactitud": round(g["correctas"] / g["total"], 3) if g["total"] else None,
            "retraso_promedio_s": round(statistics.mean(g["retrasos"]), 3) if g["retrasos"] else None,
        }
        for clave, g in por_grupo.items()
    }

    return {
        "total_llamados": len(verdad_llamados),
        "llamados_bien_entendidos": llamados_bien,
        "exactitud_llamados": round(llamados_bien / len(verdad_llamados), 3) if len(verdad_llamados) else None,
        "total_respuestas": total_respuestas,
        "respuestas_correctas_extremo_a_extremo": correctas,
        "exactitud_extremo_a_extremo": round(correctas / total_respuestas, 3) if total_respuestas else None,
        "retraso_promedio_s": round(statistics.mean(retrasos), 3) if retrasos else None,
        "retraso_maximo_s": round(max(retrasos), 3) if retrasos else None,
        "por_zona_o_canal": resumen_por_grupo,
        "detalle_respuestas": filas_detalle,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("carpeta_sesion", help="Carpeta de una sesión grabada, p. ej. servidor/grabaciones_sesion/20261020_080000")
    parser.add_argument("verdad_csv", help="CSV con lo que realmente pasó (t_ms,tipo,estudiante,canal,zona)")
    parser.add_argument("--tolerancia-s", type=float, default=TOLERANCIA_S_POR_DEFECTO)
    args = parser.parse_args()

    carpeta = Path(args.carpeta_sesion)
    resultado = evaluar(carpeta, Path(args.verdad_csv), args.tolerancia_s)

    print("=" * 70)
    print("EVALUACIÓN DE SESIÓN REAL — FASE 7")
    print("=" * 70)
    print(f"Apellidos del profesor: {resultado['llamados_bien_entendidos']}/{resultado['total_llamados']} bien entendidos"
          + (f" ({resultado['exactitud_llamados']:.1%})" if resultado["exactitud_llamados"] is not None else ""))
    print(f"Respuestas correctas de extremo a extremo: {resultado['respuestas_correctas_extremo_a_extremo']}/{resultado['total_respuestas']}"
          + (f" ({resultado['exactitud_extremo_a_extremo']:.1%})" if resultado["exactitud_extremo_a_extremo"] is not None else ""))
    if resultado["retraso_promedio_s"] is not None:
        print(f"Retraso respuesta -> marca: promedio {resultado['retraso_promedio_s']:.2f} s, máximo {resultado['retraso_maximo_s']:.2f} s")
    print("\nPor zona/canal:")
    for clave, datos in resultado["por_zona_o_canal"].items():
        exactitud = f"{datos['exactitud']:.1%}" if datos["exactitud"] is not None else "—"
        retraso = f"{datos['retraso_promedio_s']:.2f} s" if datos["retraso_promedio_s"] is not None else "—"
        print(f"  {clave}: {datos['correctas']}/{datos['total']} ({exactitud}), retraso promedio {retraso}")

    ruta_salida = carpeta / "reporte_evaluacion.json"
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    print(f"\nReporte guardado en {ruta_salida}")
    print("=" * 70)


if __name__ == "__main__":
    main()
