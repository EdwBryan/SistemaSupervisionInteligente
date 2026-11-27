"""Genera un certificado autofirmado para servir el sistema por HTTPS en la
red local. Es indispensable: el navegador del celular solo permite usar el
micrófono en páginas seguras, y con la red propia los celulares entran por
una dirección local (ej. https://192.168.x.x), no por un dominio real. El
navegador mostrará una advertencia de seguridad que hay que aceptar una vez
por celular (sección 8.2 de contexto_sistema_asistencia.md)."""

from __future__ import annotations

import datetime
import ipaddress
import socket
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

CARPETA_CERTIFICADOS = Path(__file__).resolve().parent / "certificados"


def ip_local() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def generar_si_falta(forzar: bool = False) -> tuple[Path, Path]:
    CARPETA_CERTIFICADOS.mkdir(exist_ok=True)
    ruta_cert = CARPETA_CERTIFICADOS / "cert.pem"
    ruta_llave = CARPETA_CERTIFICADOS / "llave.pem"
    if ruta_cert.exists() and ruta_llave.exists() and not forzar:
        return ruta_cert, ruta_llave

    direccion_ip = ip_local()
    llave = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    asunto = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, direccion_ip)])

    nombres_alternativos = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    try:
        nombres_alternativos.append(x509.IPAddress(ipaddress.ip_address(direccion_ip)))
    except ValueError:
        pass

    ahora = datetime.datetime.now(datetime.timezone.utc)
    certificado = (
        x509.CertificateBuilder()
        .subject_name(asunto)
        .issuer_name(asunto)
        .public_key(llave.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(ahora)
        .not_valid_after(ahora + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(nombres_alternativos), critical=False)
        .sign(llave, hashes.SHA256())
    )

    ruta_cert.write_bytes(certificado.public_bytes(serialization.Encoding.PEM))
    ruta_llave.write_bytes(
        llave.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    print(f"Certificado generado para {direccion_ip} (y localhost) en {CARPETA_CERTIFICADOS}")
    return ruta_cert, ruta_llave


if __name__ == "__main__":
    generar_si_falta(forzar=True)
