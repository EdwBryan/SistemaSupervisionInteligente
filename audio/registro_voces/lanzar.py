"""Levanta el servidor local y un túnel de Cloudflare, y muestra el enlace y el QR.

Uso:
    python lanzar.py --pin 4821 --pin-admin 9370
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import qrcode

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

BASE_DIR = Path(__file__).resolve().parent
URL_PUBLICA_ARCHIVO = BASE_DIR / "url_publica.txt"
PATRON_URL = re.compile(r"https://[a-zA-Z0-9\-]+\.trycloudflare\.com")


def verificar_cloudflared() -> None:
    if shutil.which("cloudflared"):
        return
    print("No se encontró 'cloudflared' instalado.\n")
    print("Instálalo según tu sistema y vuelve a ejecutar este script:")
    print("  Windows: winget install --id Cloudflare.cloudflared")
    print("  Mac:     brew install cloudflared")
    print(
        "  Linux:   descarga el paquete desde "
        "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
    )
    sys.exit(1)


def mostrar_qr(url: str) -> None:
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make()
    qr.print_ascii(invert=True)


def mensaje_whatsapp(url: str, pin: str) -> str:
    return (
        "Hola, para el proyecto de asistencia por voz necesito grabar tu voz. Toma unos 3 minutos.\n"
        f"1. Abre este enlace en tu celular: {url}\n"
        f"2. Escribe el PIN: {pin}\n"
        "3. Elige tu nombre, acepta el consentimiento y sigue las indicaciones.\n\n"
        "Consejos: busca un lugar sin ruido, usa siempre el mismo celular, no uses audífonos "
        "y no cubras el micrófono. Graba las 12 indicaciones de una vez. Si algo falla, avísame."
    )


def mostrar_bloque_info(url: str, pin: str, pin_admin: str) -> None:
    print("\n" + "=" * 60)
    print(f"Dirección pública: {url}")
    print(f"PIN estudiantes:   {pin}")
    print(f"PIN administrador: {pin_admin}")
    print(f"Panel de avance:   {url}/admin")
    print("=" * 60 + "\n")
    mostrar_qr(url)
    print("\nMensaje para pegar en WhatsApp:\n")
    print(mensaje_whatsapp(url, pin))
    print()


def leer_salida_cloudflared(proceso: subprocess.Popen, resultado: dict, evento: threading.Event) -> None:
    for linea in proceso.stdout:
        print(f"[cloudflared] {linea.rstrip()}")
        coincidencia = PATRON_URL.search(linea)
        if coincidencia:
            url = coincidencia.group(0)
            if resultado.get("url") != url:
                resultado["url"] = url
                URL_PUBLICA_ARCHIVO.write_text(url, encoding="utf-8")
                evento.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inicia el servidor y el túnel para grabar voces")
    parser.add_argument("--pin", required=True, help="PIN para los estudiantes (4 a 6 dígitos)")
    parser.add_argument("--pin-admin", required=True, help="PIN para el panel de administración")
    parser.add_argument("--puerto", type=int, default=8000)
    args = parser.parse_args()

    verificar_cloudflared()

    env = os.environ.copy()
    env["REGISTRO_PIN"] = args.pin
    env["REGISTRO_PIN_ADMIN"] = args.pin_admin

    print("Iniciando servidor local...")
    proceso_servidor = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "servidor:app", "--host", "0.0.0.0", "--port", str(args.puerto)],
        cwd=str(BASE_DIR),
        env=env,
    )

    time.sleep(2)

    print("Iniciando túnel de Cloudflare...")
    proceso_tunel = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://localhost:{args.puerto}"],
        cwd=str(BASE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    resultado: dict = {}
    evento = threading.Event()
    hilo = threading.Thread(target=leer_salida_cloudflared, args=(proceso_tunel, resultado, evento), daemon=True)
    hilo.start()

    if not evento.wait(timeout=30):
        print("No se pudo obtener la dirección pública a tiempo. Revisa el mensaje de 'cloudflared' arriba.")

    ultima_url_mostrada = None
    try:
        while True:
            time.sleep(1)
            url_actual = resultado.get("url")
            if url_actual and url_actual != ultima_url_mostrada:
                mostrar_bloque_info(url_actual, args.pin, args.pin_admin)
                ultima_url_mostrada = url_actual
            if proceso_servidor.poll() is not None:
                print("El servidor se detuvo inesperadamente.")
                break
            if proceso_tunel.poll() is not None:
                print("El túnel se detuvo inesperadamente.")
                break
    except KeyboardInterrupt:
        print("\nCerrando...")
    finally:
        for proceso in (proceso_tunel, proceso_servidor):
            if proceso.poll() is None:
                proceso.terminate()
        for proceso in (proceso_tunel, proceso_servidor):
            try:
                proceso.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proceso.kill()
        if URL_PUBLICA_ARCHIVO.exists():
            URL_PUBLICA_ARCHIVO.unlink()


if __name__ == "__main__":
    main()
