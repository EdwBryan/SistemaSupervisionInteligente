#!/usr/bin/env python3
"""Decide sobre un solo audio. Imprime el resultado en JSON.

Uso:
    python predecir.py audio.wav
    python predecir.py audio.wav --llamado perez_gomez_ana,perez_lopez_juan
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from asistencia.audio import cargar_audio
from asistencia.motor import MotorDecision

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Ruta al audio WAV a evaluar.")
    parser.add_argument("--llamado", default=None, help="Identificador(es) del llamado actual, separados por coma.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--modelo", default=None, help="Ruta al modelo.joblib (por defecto salidas/modelo.joblib).")
    args = parser.parse_args()

    motor = MotorDecision.cargar(args.config, args.modelo)
    frecuencia_hz = motor.config.get("audio", "frecuencia_hz", default=16000)
    audio = cargar_audio(Path(args.audio), frecuencia_hz)
    candidatos = args.llamado.split(",") if args.llamado else None

    resultado = motor.decidir_audio(audio, frecuencia_hz, candidatos)
    salida = {
        "archivo": args.audio,
        "decision": resultado["decision"],
        "estudiante": resultado["estudiante"],
        "confianza": resultado["confianza"],
        "similitud": resultado["similitud"],
        "llamado": candidatos,
        "mejores_opciones": [{"estudiante": c, "probabilidad": float(p)} for c, p in resultado["mejores_opciones"]],
    }
    print(json.dumps(salida, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
