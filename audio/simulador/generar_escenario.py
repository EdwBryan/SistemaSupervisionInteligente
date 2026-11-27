#!/usr/bin/env python3
"""Genera un escenario de prueba para el simulador de aula: varios "llamados"
del profesor (algunos con apellido compartido por más de un estudiante, como
pide la sección 14 de contexto_sistema_asistencia.md), usando audio REAL de
estudiantes ya inscritos. Cada respuesta se copia a 2-4 "canales" (celulares)
con degradación distinta (ganancia, ruido, filtro), para probar la fusión.

Uso:
    python simulador/generar_escenario.py --salida escenario
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RAIZ_MODELO = RAIZ_PROYECTO / "modelo_asistencia"
sys.path.insert(0, str(RAIZ_MODELO))

from asistencia.audio import cargar_audio, guardar_wav  # noqa: E402
from asistencia.aumento import cambiar_volumen, filtro_dispositivo, ruido_fondo  # noqa: E402
from asistencia.clasificador import ModeloAsistencia  # noqa: E402
from asistencia.config import cargar_config  # noqa: E402
from asistencia.datos import (  # noqa: E402
    construir_manifiesto,
    construir_mapa_oficial_a_carpeta,
    particion_entrenamiento_validacion,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

FRECUENCIA_HZ = 16000


def construir_grupos_por_apellido(estudiantes: pd.DataFrame) -> dict[str, list[str]]:
    grupos: dict[str, list[str]] = {}
    for _, fila in estudiantes.iterrows():
        for apellido in (fila["apellido1"], fila["apellido2"]):
            grupos.setdefault(apellido, []).append(fila["id"])
    return grupos


def construir_mapa_clips_validacion(config, carpeta_grabaciones: Path) -> dict[str, list[str]]:
    """Reproduce la misma partición que usó entrenar.py (misma semilla y
    mismo clips_por_estudiante) para saber qué audios quedaron reservados
    para validación de cada estudiante: son los únicos que el modelo nunca
    vio, así que son los correctos para probar el sistema de verdad."""
    sesion = config.get("rutas", "sesion_entrenamiento", default="sesion1")
    manifiesto = construir_manifiesto(carpeta_grabaciones, sesion)
    _, validacion, _ = particion_entrenamiento_validacion(
        manifiesto,
        config.get("validacion", "clips_por_estudiante", default=2),
        config.get("semilla", default=42),
    )
    mapa: dict[str, list[str]] = {}
    for _, fila in validacion.iterrows():
        mapa.setdefault(fila["estudiante"], []).append(fila["ruta"])
    return mapa


def encontrar_clip_real(carpeta_grabaciones: Path, slug: str, mapa_clips_validacion: dict[str, list[str]]) -> Path | None:
    """Prefiere un audio reservado para validación (nunca visto en
    entrenamiento); si no hay ninguno reservado para ese estudiante, usa
    cualquiera de sus tomas de 'presente'."""
    clips_validacion = mapa_clips_validacion.get(slug)
    if clips_validacion:
        return Path(clips_validacion[0])
    carpeta = carpeta_grabaciones / slug
    if not carpeta.exists():
        return None
    clips = sorted(carpeta.glob("presente_*.wav"))
    return clips[0] if clips else None


def generar_canales(
    audio_original: np.ndarray, rng: np.random.Generator, n_canales: int
) -> list[np.ndarray]:
    canales = [audio_original.copy()]  # el primer canal queda "limpio" (el mejor ubicado)
    for _ in range(n_canales - 1):
        canal = cambiar_volumen(audio_original, rng, (-14, -2))
        canal = filtro_dispositivo(canal, FRECUENCIA_HZ, rng)
        canal = ruido_fondo(canal, rng, snr_db=(3, 15))
        canales.append(canal)
    return canales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", default=str(RAIZ_PROYECTO / "simulador" / "escenario"))
    parser.add_argument("--semilla", type=int, default=7)
    args = parser.parse_args()

    carpeta_salida = Path(args.salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.semilla)

    estudiantes = pd.read_csv(RAIZ_MODELO / "datos" / "estudiantes.csv", encoding="utf-8-sig")
    modelo: ModeloAsistencia = ModeloAsistencia.cargar(RAIZ_MODELO / "salidas" / "modelo.joblib")
    inscritos_carpeta = set(c for c in modelo.clases if c != "__desconocido__")
    carpeta_grabaciones = RAIZ_MODELO / "datos" / "grabaciones" / "sesion1"

    config_modelo = cargar_config(str(RAIZ_MODELO / "config.yaml"))
    mapa_clips_validacion = construir_mapa_clips_validacion(config_modelo, carpeta_grabaciones)

    # Se compara contra las clases que el modelo realmente conoce, no contra
    # todas las carpetas en disco (una carpeta vacía no es un estudiante inscrito).
    mapa_oficial_a_carpeta = construir_mapa_oficial_a_carpeta(estudiantes, list(inscritos_carpeta))
    mapa_carpeta_a_oficial = {v: k for k, v in mapa_oficial_a_carpeta.items()}

    grupos_por_apellido = construir_grupos_por_apellido(estudiantes)

    def candidatos_inscritos_de(apellido: str) -> list[str]:
        """Ids oficiales de ese apellido cuya carpeta real está inscrita en el modelo."""
        return [
            id_
            for id_ in grupos_por_apellido.get(apellido, [])
            if mapa_oficial_a_carpeta.get(id_) in inscritos_carpeta
        ]

    def id_oficial_de_carpeta(slug: str) -> str:
        return mapa_carpeta_a_oficial.get(slug, slug)

    # Eventos pensados a mano para cubrir los casos importantes de la sección 14:
    # apellido compartido, llamado libre, sin huella, y una respuesta ambigua
    # (donde ya sabemos, por la validación de la Fase 1, que el modelo pide repetir).
    eventos_definidos = [
        {
            "descripcion": "Apellido 'Flores' compartido (3 en la lista, 2 inscritos): responde Diego.",
            "apellido_llamado": "Flores",
            "candidatos": candidatos_inscritos_de("Flores"),
            "estudiante_real": "diego_flores_rodriguez",
            "n_canales": 3,
        },
        {
            "descripcion": "Apellido 'Rodriguez' compartido (aparece como 1º o 2º apellido): responde Bryan.",
            "apellido_llamado": "Rodriguez",
            "candidatos": candidatos_inscritos_de("Rodriguez"),
            "estudiante_real": "bryan_david_edwards_rodriguez",
            "n_canales": 3,
        },
        {
            "descripcion": "Apellido 'Ruiz' compartido: responde Angel.",
            "apellido_llamado": "Ruiz",
            "candidatos": candidatos_inscritos_de("Ruiz"),
            "estudiante_real": "angel_eduardo_torres_ruiz",
            "n_canales": 2,
        },
        {
            "descripcion": "Respuesta libre, sin llamado previo: responde Renzo.",
            "apellido_llamado": None,
            "candidatos": None,
            "estudiante_real": "renzo_principe_guadiamos",
            "n_canales": 4,
        },
        {
            "descripcion": "Apellido de alguien SIN huella de voz (forzado): nadie de los candidatos está inscrito.",
            "apellido_llamado": "Ramos (forzado sin huella)",
            "candidatos": ["flores_ramos_fernando_jose"],
            "estudiante_real": None,
            "audio_de_prueba": "isai_samuel_bejarano_benites",
            "n_canales": 2,
        },
        {
            "descripcion": "Respuesta de alguien con pocas tomas y baja exactitud en validación: se espera 'repetir'.",
            "apellido_llamado": "Mori",
            "candidatos": candidatos_inscritos_de("Mori"),
            "estudiante_real": "franco_mori_galarza",
            "n_canales": 2,
        },
        {
            "descripcion": "Se llama a alguien y nadie responde: debe quedar ausente al cerrar la sesión.",
            "apellido_llamado": "Arhuis Chigne",
            "candidatos": candidatos_inscritos_de("Arhuis Chigne") or ["arhuis_chigne_walter_enrique"],
            "estudiante_real": None,
            "sin_respuesta": True,
            "n_canales": 0,
        },
    ]

    tiempo_s = 0.0
    eventos_finales = []
    for evento in eventos_definidos:
        tiempo_llamado = tiempo_s
        tiempo_respuesta = tiempo_s + 2.0

        archivos_canal = []
        audio_nunca_visto = None
        if not evento.get("sin_respuesta"):
            slug_audio = evento.get("audio_de_prueba", evento["estudiante_real"])
            ruta_clip = encontrar_clip_real(carpeta_grabaciones, slug_audio, mapa_clips_validacion)
            if ruta_clip is None:
                print(f"Aviso: no se encontró audio real para '{slug_audio}'; se omite el evento.")
                tiempo_s += 12.0
                continue
            audio_nunca_visto = str(ruta_clip) in {c for clips in mapa_clips_validacion.values() for c in clips}
            audio_original = cargar_audio(ruta_clip, FRECUENCIA_HZ)
            canales = generar_canales(audio_original, rng, evento["n_canales"])
            for i, audio_canal in enumerate(canales):
                nombre_archivo = f"evento{len(eventos_finales):02d}_canal{i:02d}.wav"
                guardar_wav(carpeta_salida / nombre_archivo, audio_canal, FRECUENCIA_HZ)
                archivos_canal.append(nombre_archivo)

        estudiante_real = evento["estudiante_real"]
        if estudiante_real is not None:
            # Los eventos están escritos a mano con el nombre de carpeta (más fácil
            # de verificar a simple vista); se traduce a id oficial para que coincida
            # con las claves que usa EstadoAsistencia.
            estudiante_real = id_oficial_de_carpeta(estudiante_real)

        eventos_finales.append(
            {
                "indice": len(eventos_finales),
                "descripcion": evento["descripcion"],
                "tiempo_llamado_s": tiempo_llamado,
                "tiempo_respuesta_s": tiempo_respuesta,
                "apellido_llamado": evento["apellido_llamado"],
                "candidatos": evento["candidatos"],
                "estudiante_real": estudiante_real,
                "sin_respuesta": evento.get("sin_respuesta", False),
                "archivos_canal": archivos_canal,
                "audio_nunca_visto_en_entrenamiento": audio_nunca_visto,
            }
        )
        tiempo_s += 12.0

    ruta_escenario = carpeta_salida / "escenario.json"
    ruta_escenario.write_text(
        json.dumps(
            {"eventos": eventos_finales, "mapa_oficial_a_carpeta": mapa_oficial_a_carpeta},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Escenario generado con {len(eventos_finales)} eventos en: {carpeta_salida}")
    for evento in eventos_finales:
        print(f"  [{evento['indice']}] {evento['descripcion']}")


if __name__ == "__main__":
    main()
