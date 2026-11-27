#!/usr/bin/env python3
"""Levanta el servidor de audio en vivo con HTTPS local y muestra la
dirección y el QR para que los celulares se conecten (Fase 4).

Uso:
    python lanzar_servidor.py --pin 1234
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

import qrcode

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


def ip_local() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def mostrar_qr(url: str) -> None:
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make()
    qr.print_ascii(invert=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True, help="PIN que deben escribir los celulares en /microfono")
    parser.add_argument("--puerto", type=int, default=8443)
    parser.add_argument("--sin-microfono-laptop", action="store_true", help="No usar el micrófono de esta computadora como canal.")
    args = parser.parse_args()

    from servidor.generar_certificado import generar_si_falta

    ruta_cert, ruta_llave = generar_si_falta()

    env = os.environ.copy()
    env["REGISTRO_PIN_VIVO"] = args.pin
    if args.sin_microfono_laptop:
        env["USAR_MICROFONO_LAPTOP"] = "0"

    direccion_ip = ip_local()
    url = f"https://{direccion_ip}:{args.puerto}/microfono"

    print("=" * 70)
    print("ANTES DE CONECTAR LOS CELULARES:")
    print("1. Crea la red WiFi propia en esta laptop (Windows):")
    print("   Configuración > Red e Internet > Zona con cobertura inalámbrica móvil > Activar.")
    print("   (o usa un router portátil). Conecta los celulares a esa red, no a otra.")
    print(f"2. En cada celular, abre: {url}")
    print("   El navegador va a mostrar una advertencia de seguridad (el certificado es")
    print("   autofirmado, no de una autoridad reconocida): hay que aceptarla una vez por celular.")
    print(f"3. PIN para conectarse: {args.pin}")
    print("=" * 70)
    mostrar_qr(url)
    print(f"\nPanel del profesor: https://{direccion_ip}:{args.puerto}/panel")
    print(f"(API cruda, sin interfaz: https://{direccion_ip}:{args.puerto}/api/estado)\n")

    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "servidor.app:app",
                "--host",
                "0.0.0.0",
                "--port",
                str(args.puerto),
                "--ssl-certfile",
                str(ruta_cert),
                "--ssl-keyfile",
                str(ruta_llave),
            ],
            cwd=str(BASE_DIR),
            env=env,
        )
    except KeyboardInterrupt:
        print("\nCerrando...")


if __name__ == "__main__":
    main()
