#!/usr/bin/env python3
"""Mide el modelo con una sesión completa o con una toma del aula etiquetada
a mano, en tres escenarios: libre, con nombre llamado y suplantación.

Uso:
    python evaluar.py --sesion sesion2
    python evaluar.py --sesion sesion2 --tipos presente,nombre --desconocidos-prueba datos/desconocidos_prueba
    python evaluar.py --csv verdad.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asistencia import datos
from asistencia.audio import cargar_audio, recortar_silencio
from asistencia.clasificador import ModeloAsistencia
from asistencia.config import cargar_config
from asistencia.embeddings import obtener_extractor
from asistencia.metricas import calcular_metricas, desglose_por_grupo, exactitud_por_estudiante, matriz_confusion

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def preprocesar(ruta: str, config) -> np.ndarray:
    frecuencia_hz = config.get("audio", "frecuencia_hz", default=16000)
    audio = cargar_audio(Path(ruta), frecuencia_hz)
    if config.get("audio", "recortar_silencio", default=True):
        audio = recortar_silencio(
            audio,
            frecuencia_hz,
            umbral_silencio_db=config.get("audio", "umbral_silencio_db", default=35),
            margen_s=config.get("audio", "margen_s", default=0.3),
            largo_minimo_s=config.get("audio", "largo_minimo_s", default=0.5),
        )
    return audio


def construir_tabla_por_sesion(config, sesion: str, tipos: list[str], carpeta_desconocidos_prueba: Path | None) -> pd.DataFrame:
    carpeta_sesion = config.ruta("rutas", "grabaciones") / sesion
    manifiesto = datos.construir_manifiesto(carpeta_sesion, sesion)
    manifiesto = manifiesto[manifiesto["tipo"].isin(tipos)]
    tabla = manifiesto.rename(columns={"estudiante": "verdad"})[["ruta", "verdad", "dispositivo"]]
    tabla["zona"] = ""
    tabla["llamado"] = None
    if carpeta_desconocidos_prueba and carpeta_desconocidos_prueba.exists():
        filas_desc = [
            {"ruta": str(p), "verdad": "", "dispositivo": "desconocido", "zona": "", "llamado": None}
            for p in sorted(carpeta_desconocidos_prueba.glob("*.wav"))
        ]
        tabla = pd.concat([tabla, pd.DataFrame(filas_desc)], ignore_index=True)
    return tabla


def construir_tabla_por_csv(ruta_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(ruta_csv, encoding="utf-8-sig")
    df = df[~df["estudiante_verdad"].isin(["profesor", "ignorar"])].copy()
    df["verdad"] = df["estudiante_verdad"].apply(lambda v: "" if str(v).lower() == "ninguno" else v)
    df["llamado"] = df.get("llamado", pd.Series([None] * len(df))).apply(
        lambda v: str(v).split(";") if isinstance(v, str) and v.strip() else None
    )
    df["zona"] = df.get("zona", "")
    df["dispositivo"] = df.get("dispositivo", "desconocido")
    df["ruta"] = df["archivo"]
    return df[["ruta", "verdad", "dispositivo", "zona", "llamado"]]


def evaluar_escenario(modelo: ModeloAsistencia, vectores: np.ndarray, tabla: pd.DataFrame, candidatos_por_fila: list) -> pd.DataFrame:
    filas = []
    for vector, (_, fila), candidatos in zip(vectores, tabla.iterrows(), candidatos_por_fila):
        resultado = modelo.decidir(vector, candidatos)
        filas.append(
            {
                "verdad": fila["verdad"],
                "estudiante_marcado": resultado["estudiante"] or "",
                "decision": resultado["decision"],
                "zona": fila.get("zona", ""),
                "dispositivo": fila.get("dispositivo", "desconocido"),
            }
        )
    return pd.DataFrame(filas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sesion", default=None)
    parser.add_argument("--tipos", default="presente,nombre")
    parser.add_argument("--desconocidos-prueba", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--nombre", default=None, help="Nombre de la carpeta de resultados (por defecto, la sesión o el csv).")
    args = parser.parse_args()

    if not args.sesion and not args.csv:
        print("Debes indicar --sesion o --csv.")
        sys.exit(1)

    config = cargar_config(args.config)
    carpeta_salidas = config.ruta("rutas", "salidas")

    ruta_modelo = carpeta_salidas / "modelo.joblib"
    if not ruta_modelo.exists():
        print(f"No existe {ruta_modelo}. Ejecuta primero entrenar.py.")
        sys.exit(1)
    modelo = ModeloAsistencia.cargar(ruta_modelo)
    extractor = obtener_extractor(config, backend=modelo.backend_embeddings)

    if args.csv:
        tabla = construir_tabla_por_csv(Path(args.csv))
        nombre = args.nombre or Path(args.csv).stem
    else:
        tipos = [t.strip() for t in args.tipos.split(",")]
        carpeta_desc = Path(args.desconocidos_prueba) if args.desconocidos_prueba else None
        tabla = construir_tabla_por_sesion(config, args.sesion, tipos, carpeta_desc)
        nombre = args.nombre or args.sesion

    if tabla.empty:
        print("No hay audios para evaluar con esos parámetros.")
        sys.exit(1)

    print(f"Calculando vectores para {len(tabla)} audio(s)...")
    vectores = [extractor.extraer(preprocesar(ruta, config)) for ruta in tqdm(tabla["ruta"].tolist())]
    vectores = np.vstack(vectores)

    estudiantes_conocidos = [c for c in modelo.clases if c != "__desconocido__"]
    rng = np.random.default_rng(config.get("semilla", default=42))

    candidatos_libre = [None] * len(tabla)
    candidatos_con_llamado = [
        (fila["llamado"] if fila["llamado"] else ([fila["verdad"]] if fila["verdad"] else None))
        for _, fila in tabla.iterrows()
    ]
    candidatos_suplantacion = []
    for _, fila in tabla.iterrows():
        otros = [e for e in estudiantes_conocidos if e != fila["verdad"]]
        candidatos_suplantacion.append([rng.choice(otros)] if otros else None)

    carpeta_resultado = carpeta_salidas / f"evaluacion_{nombre}"
    carpeta_resultado.mkdir(parents=True, exist_ok=True)

    resumen = {}
    for nombre_escenario, candidatos in (
        ("libre", candidatos_libre),
        ("con_nombre_llamado", candidatos_con_llamado),
        ("suplantacion", candidatos_suplantacion),
    ):
        tabla_resultado = evaluar_escenario(modelo, vectores, tabla, candidatos)
        metricas = calcular_metricas(tabla_resultado)
        if nombre_escenario == "suplantacion":
            marcados = tabla_resultado["decision"].isin(["presente", "otro_estudiante"])
            metricas["suplantacion_aceptada"] = float(marcados.mean()) if len(tabla_resultado) else 0.0
        resumen[nombre_escenario] = metricas
        tabla_resultado.to_csv(carpeta_resultado / f"detalle_{nombre_escenario}.csv", index=False, encoding="utf-8")
        matriz_confusion(tabla_resultado).to_csv(carpeta_resultado / f"matriz_confusion_{nombre_escenario}.csv", encoding="utf-8")
        if nombre_escenario == "libre":
            exactitud_por_estudiante(tabla_resultado).to_csv(
                carpeta_resultado / "exactitud_por_estudiante.csv", index=False, encoding="utf-8"
            )
            for columna in ("zona", "dispositivo"):
                desglose = desglose_por_grupo(tabla_resultado, columna)
                if not desglose.empty:
                    desglose.to_csv(carpeta_resultado / f"desglose_por_{columna}.csv", index=False, encoding="utf-8")

    (carpeta_resultado / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(resumen).T.to_csv(carpeta_resultado / "resumen.csv", encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"RESULTADOS: {nombre}")
    print("=" * 60)
    for nombre_escenario, metricas in resumen.items():
        print(f"\n[{nombre_escenario}]")
        for clave, valor in metricas.items():
            if isinstance(valor, float):
                print(f"  {clave}: {valor:.1%}")
            else:
                print(f"  {clave}: {valor}")
    print(f"\nResultados completos en: {carpeta_resultado}")


if __name__ == "__main__":
    main()
