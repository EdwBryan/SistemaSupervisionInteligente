#!/usr/bin/env python3
"""Corre una asistencia simulada con varios canales, a partir de un escenario
generado por generar_escenario.py. El llamado se fija manualmente (apellido
de cada evento) — el reconocimiento automático del apellido del profesor es
de la Fase 5. Imprime y guarda presentes, repeticiones y métricas.

Uso:
    python simulador/simular_asistencia.py --escenario simulador/escenario
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RAIZ_MODELO = RAIZ_PROYECTO / "modelo_asistencia"
sys.path.insert(0, str(RAIZ_MODELO))
sys.path.insert(0, str(RAIZ_PROYECTO))

from asistencia.audio import cargar_audio  # noqa: E402
from asistencia.motor import MotorDecision  # noqa: E402
from servidor.procesamiento.estado_asistencia import EstadoAsistencia  # noqa: E402
from servidor.procesamiento.procesar import procesar_ventana  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

FRECUENCIA_HZ = 16000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--escenario", default=str(RAIZ_PROYECTO / "simulador" / "escenario"))
    parser.add_argument("--config", default=None, help="config.yaml de modelo_asistencia (por defecto el de ahí).")
    args = parser.parse_args()

    carpeta_escenario = Path(args.escenario)
    datos_escenario = json.loads((carpeta_escenario / "escenario.json").read_text(encoding="utf-8"))
    eventos = datos_escenario["eventos"]
    mapa_oficial_a_carpeta = datos_escenario["mapa_oficial_a_carpeta"]

    motor = MotorDecision.cargar(args.config)
    estudiantes_oficiales = pd.read_csv(RAIZ_MODELO / "datos" / "estudiantes.csv", encoding="utf-8-sig")["id"].tolist()

    estado = EstadoAsistencia(
        estudiantes_del_curso=estudiantes_oficiales,
        mapa_oficial_a_carpeta=mapa_oficial_a_carpeta,
        ventana_llamado_s=8.0,
    )

    print("=" * 70)
    print("SIMULACIÓN DE ASISTENCIA")
    print("=" * 70)

    aciertos = 0
    comparables = 0

    for evento in eventos:
        marca_visto = ""
        if evento.get("audio_nunca_visto_en_entrenamiento") is True:
            marca_visto = " [audio nunca visto en entrenamiento]"
        elif evento.get("audio_nunca_visto_en_entrenamiento") is False:
            marca_visto = " [aviso: este audio SÍ se usó en entrenamiento]"
        print(f"\n[{evento['indice']}] {evento['descripcion']}{marca_visto}")

        if evento["candidatos"]:
            estado.fijar_llamado(evento["candidatos"], evento["tiempo_llamado_s"])
            print(f"  Llamado: apellido '{evento['apellido_llamado']}' -> candidatos: {evento['candidatos']}")
        elif evento["apellido_llamado"]:
            estado.marcar_llamado_no_entendido()
            print(f"  Llamado '{evento['apellido_llamado']}' no entendido (sin candidatos inscritos).")
        else:
            print("  Sin llamado previo (respuesta libre).")

        if evento["sin_respuesta"]:
            print("  Nadie respondió.")
            continue

        canales_audio = {
            f"canal_{i:02d}": cargar_audio(carpeta_escenario / nombre, FRECUENCIA_HZ)
            for i, nombre in enumerate(evento["archivos_canal"])
        }
        resultados = procesar_ventana(
            canales_audio, FRECUENCIA_HZ, motor, estado, desplazamiento_s=evento["tiempo_respuesta_s"]
        )

        for r in resultados:
            print(
                f"  -> decisión: {r.decision}  estudiante: {r.estudiante}  "
                f"confianza: {r.confianza:.2f}  similitud: {r.similitud:.2f}  canales usados: {r.canales}"
            )

        if evento["estudiante_real"] is not None:
            comparables += 1
            marcado = resultados[0].estudiante if resultados else None
            decision = resultados[0].decision if resultados else "sin_evento"
            correcto = decision in ("presente", "otro_estudiante") and marcado == evento["estudiante_real"]
            aciertos += int(correcto)
            print(f"  Verdad: {evento['estudiante_real']}  ¿Correcto?: {'sí' if correcto else 'no'}")
        elif evento["candidatos"] and not any(
            mapa_oficial_a_carpeta.get(c) in motor.estudiantes_inscritos for c in evento["candidatos"]
        ):
            decision = resultados[0].decision if resultados else "sin_evento"
            print(f"  Verdad: nadie inscrito en los candidatos -> se esperaba 'sin_huella' (dio '{decision}').")

    estado.cerrar_sesion()
    resumen = estado.resumen()

    print("\n" + "=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)
    print(f"Conteo de estados: {resumen['conteo']}")
    print(f"Total de eventos de audio procesados: {resumen['total_eventos']}")
    if comparables:
        print(f"Exactitud en los eventos con verdad conocida: {aciertos}/{comparables} ({aciertos/comparables:.1%})")

    carpeta_escenario.mkdir(parents=True, exist_ok=True)
    (carpeta_escenario / "resultado.json").write_text(
        json.dumps(
            {
                "resumen": resumen,
                "aciertos": aciertos,
                "comparables": comparables,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nResultado guardado en: {carpeta_escenario / 'resultado.json'}")


if __name__ == "__main__":
    main()
