#!/usr/bin/env python3
"""Simula un celular conectado a /ws/microfono: transmite un audio real por
WebSocket en bloques de ~30 ms, con el ritmo real del audio (para probar el
servidor sin tener un celular físico).

Uso:
    python servidor/pruebas/cliente_celular_simulado.py audio.wav --canal fondo --pin 1234
"""

from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import sys
from pathlib import Path

import soundfile as sf
import websockets

if sys.platform == "win32":
    # El bucle de eventos por defecto en Windows (Proactor) a veces se cuelga
    # al conectar por WebSocket+TLS a localhost; el bucle Selector no tiene ese problema.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

TAMANO_BLOQUE_S = 0.03


async def transmitir(ruta_audio: Path, url: str, pin: str, canal: str) -> None:
    datos, frecuencia_hz = sf.read(str(ruta_audio), dtype="float32", always_2d=False)
    if datos.ndim > 1:
        datos = datos.mean(axis=1)

    contexto_ssl = ssl.create_default_context()
    contexto_ssl.check_hostname = False
    contexto_ssl.verify_mode = ssl.CERT_NONE

    async with websockets.connect(url, ssl=contexto_ssl) as conexion:
        await conexion.send(json.dumps({"pin": pin, "canal": canal, "frecuencia_hz": frecuencia_hz}))
        respuesta = json.loads(await conexion.recv())
        print(f"[{canal}] conectado: {respuesta}")

        tamano_bloque = max(1, int(TAMANO_BLOQUE_S * frecuencia_hz))
        for inicio in range(0, len(datos), tamano_bloque):
            bloque = datos[inicio : inicio + tamano_bloque]
            await conexion.send(bloque.tobytes())
            await asyncio.sleep(TAMANO_BLOQUE_S)
        print(f"[{canal}] audio enviado por completo ({len(datos) / frecuencia_hz:.2f} s).")
        await asyncio.sleep(2.0)  # deja tiempo a que el servidor procese la última ventana


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Archivo WAV a transmitir.")
    parser.add_argument("--canal", default="canal_prueba")
    parser.add_argument("--pin", required=True)
    parser.add_argument("--url", default="wss://127.0.0.1:8443/ws/microfono")
    args = parser.parse_args()

    asyncio.run(transmitir(Path(args.audio), args.url, args.pin, args.canal))


if __name__ == "__main__":
    main()
