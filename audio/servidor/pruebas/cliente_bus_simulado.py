#!/usr/bin/env python3
"""Simula al grupo de video conectado a /bus (sección 9 de
contexto_sistema_asistencia.md): manda un evento `video.uso_celular` de
ejemplo y muestra todo lo que llega del lado de audio (`audio.llamado`,
`audio.asistencia`), para probar el bus sin tener su programa de video.

Uso:
    python servidor/pruebas/cliente_bus_simulado.py --pin 1234
    python servidor/pruebas/cliente_bus_simulado.py --pin 1234 --segundos 30 --sin-enviar
"""

from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import sys
import time

import websockets

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def escuchar(conexion, segundos: float) -> None:
    fin = time.monotonic() + segundos
    while time.monotonic() < fin:
        restante = fin - time.monotonic()
        try:
            mensaje = await asyncio.wait_for(conexion.recv(), timeout=max(0.1, restante))
        except asyncio.TimeoutError:
            break
        print(f"[bus] recibido: {mensaje}")


async def simular(url: str, pin: str, segundos: float, enviar: bool) -> None:
    contexto_ssl = ssl.create_default_context()
    contexto_ssl.check_hostname = False
    contexto_ssl.verify_mode = ssl.CERT_NONE

    url_con_pin = f"{url}?pin={pin}"
    async with websockets.connect(url_con_pin, ssl=contexto_ssl) as conexion:
        print(f"[bus] conectado a {url}")
        if enviar:
            evento = {
                "tipo": "video.uso_celular",
                "fuente": "video",
                "t": int(time.time() * 1000),
                "zona": "fila_3_derecha",
                "confianza": 0.87,
            }
            await conexion.send(json.dumps(evento, ensure_ascii=False))
            print(f"[bus] enviado: {evento}")
        await escuchar(conexion, segundos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--url", default="wss://127.0.0.1:8443/bus")
    parser.add_argument("--segundos", type=float, default=15.0, help="Cuánto tiempo escuchar el bus.")
    parser.add_argument("--sin-enviar", dest="enviar", action="store_false", help="Solo escuchar, no mandar el evento de ejemplo.")
    args = parser.parse_args()

    asyncio.run(simular(args.url, args.pin, args.segundos, args.enviar))


if __name__ == "__main__":
    main()
