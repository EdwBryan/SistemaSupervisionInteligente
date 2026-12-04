# ============================================================
# PAGINA PUBLICA (TUNEL DE CLOUDFLARE)
# Inicia la pagina y dos tuneles de Cloudflare (sin cuenta):
#   - pagina: puerto 8501
#   - video de la camara: puerto 8502
# Los links publicos y una clave para las visitas se guardan en
# resultados/tunel.json, que la pagina lee para mostrarlos.
#
# Uso (desde la raiz del proyecto): INICIAR.bat
# ============================================================

import os
import re
import sys
import json
import time
import secrets
import shutil
import socket
import threading
import subprocess
import webbrowser

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Windows: herramientas/cloudflared.exe (lo descarga INICIAR.bat).
# Linux/macOS: el cloudflared instalado en el sistema (INICIAR.sh).
CLOUDFLARED = (os.path.join(RAIZ, "herramientas", "cloudflared.exe") if os.name == "nt"
               else shutil.which("cloudflared") or os.path.join(RAIZ, "herramientas", "cloudflared"))

# --local: sin links publicos (solo esta laptop y la misma wifi)
SOLO_LOCAL = "--local" in sys.argv
RUTA_TUNEL = os.path.join(RAIZ, "resultados", "tunel.json")

PUERTO_PAGINA = 8501
PUERTO_VIDEO = 8502

def atar_procesos_hijos():
    """
    Windows: mete este proceso en un Job que mata a todos sus hijos
    (cloudflared y streamlit) cuando se cierra la ventana con la X.
    Sin esto los tuneles quedaban abiertos y ocupaban los puertos.
    """

    if os.name != "nt":
        return

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    class LIMITES(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class LIMITES_EXT(ctypes.Structure):
        _fields_ = [
            ("Basic", LIMITES),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = kernel32.CreateJobObjectW(None, None)
    info = LIMITES_EXT()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    atar_procesos_hijos.job = job  # mantener el handle abierto


def abrir_navegador_cuando_este_lista():

    def esperar():
        import urllib.request
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://localhost:{PUERTO_PAGINA}", timeout=2)
                webbrowser.open(f"http://localhost:{PUERTO_PAGINA}")
                return
            except OSError:
                time.sleep(1)

    threading.Thread(target=esperar, daemon=True).start()


def ip_local():

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "localhost"


CARPETA_AUDIO = os.path.join(RAIZ, "audio")
PUERTO_AUDIO = 8443


def _renovar_certificado_si_cambio_ip():
    """
    El certificado HTTPS de AUDIO lleva la IP de la laptop. Si la laptop
    cambio de red (otra IP), se borra para que AUDIO cree uno nuevo y el
    link del celular funcione.
    """

    carpeta = os.path.join(CARPETA_AUDIO, "servidor", "certificados")
    ruta = os.path.join(carpeta, "cert.pem")

    if not os.path.exists(ruta):
        return

    try:
        from cryptography import x509
        with open(ruta, "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())
        ips = [str(i) for i in cert.extensions.get_extension_for_class(
            x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress)]
    except Exception:
        ips = []

    if ip_actual() not in ips:
        for nombre in ("cert.pem", "llave.pem"):
            try:
                os.remove(os.path.join(carpeta, nombre))
            except OSError:
                pass


def ip_actual():

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def iniciar_audio(pin):
    """
    Levanta el sistema del grupo AUDIO (asistencia por voz) en la misma
    laptop. Su salida va a resultados/audio.log para no ensuciar la ventana.
    """

    lanzador = os.path.join(CARPETA_AUDIO, "lanzar_servidor.py")

    if not os.path.exists(lanzador):
        print("  (Sin carpeta audio/: la seccion Asistencia queda desactivada)")
        return None

    # El modelo se entrena con las voces del salon (datos personales): no viene
    # en el repositorio. Sin el, el servidor de AUDIO no puede arrancar.
    if not os.path.exists(os.path.join(CARPETA_AUDIO, "modelo_asistencia", "salidas", "modelo.joblib")):
        print("  Asistencia (celulares) desactivada: falta audio/modelo_asistencia/salidas/modelo.joblib.")
        print("  Se crea con las voces de tu salon: README, seccion 'Que no viene en el repositorio y como crearlo'.")
        print("  La voz en la seccion Video funciona igual.")
        return None

    _renovar_certificado_si_cambio_ip()

    registro = open(os.path.join(RAIZ, "resultados", "audio.log"), "w", encoding="utf-8")

    return subprocess.Popen(
        [sys.executable, lanzador, "--pin", pin, "--puerto", str(PUERTO_AUDIO)],
        cwd=CARPETA_AUDIO,
        stdout=registro,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}
    )


PATRON_LINK = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def abrir_tunel(puerto, nombre, links, https=False):
    """
    Lanza cloudflared y guarda el link publico cuando aparece en su salida.
    AUDIO usa HTTPS con certificado propio: el tunel no lo verifica, y el
    celular recibe el certificado valido de Cloudflare (sin avisos).
    """

    origen = f"https://localhost:{puerto}" if https else f"http://localhost:{puerto}"
    extra = ["--no-tls-verify"] if https else []

    proceso = subprocess.Popen(
        [CLOUDFLARED, "tunnel", "--no-autoupdate", "--url", origen, *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    def leer():
        for linea in proceso.stdout:
            encontrado = PATRON_LINK.search(linea)
            if encontrado and nombre not in links:
                links[nombre] = encontrado.group(0)

    threading.Thread(target=leer, daemon=True).start()

    return proceso


def main():

    tunel = not SOLO_LOCAL and os.path.exists(CLOUDFLARED)

    if not tunel and not SOLO_LOCAL:
        print("No se encontro cloudflared: la pagina funciona sin link publico.")

    atar_procesos_hijos()

    os.makedirs(os.path.dirname(RUTA_TUNEL), exist_ok=True)

    if os.path.exists(RUTA_TUNEL):
        os.remove(RUTA_TUNEL)

    clave = f"{secrets.randbelow(10 ** 6):06d}"  # solo numeros: el celular pide el PIN con teclado numerico

    links = {}
    procesos = []

    proceso_audio = iniciar_audio(clave)
    if proceso_audio:
        procesos.append(proceso_audio)

    if tunel:
        procesos += [
            abrir_tunel(PUERTO_PAGINA, "pagina", links),
            abrir_tunel(PUERTO_VIDEO, "video", links)
        ]
        if proceso_audio:
            procesos.append(abrir_tunel(PUERTO_AUDIO, "audio", links, https=True))

        esperados = 3 if proceso_audio else 2

        print("Creando los links publicos...")

        inicio = time.time()

        while len(links) < esperados and time.time() - inicio < 60:
            time.sleep(0.5)

    publico = "pagina" in links and "video" in links

    with open(RUTA_TUNEL, "w", encoding="utf-8") as f:
        json.dump({**links, "clave": clave, "pid": os.getpid()}, f, indent=2)

    print()
    print("=" * 66)
    if publico:
        print(f"  Pagina (cualquier red):     {links['pagina']}")
    elif tunel:
        print("  AVISO: Cloudflare no creo los links publicos (internet o limite temporal).")
        print("  Todo funciona igual en esta laptop y en la misma wifi:")
    print(f"  Pagina (esta laptop):       http://localhost:{PUERTO_PAGINA}")
    print(f"  Pagina (misma wifi):        http://{ip_actual()}:{PUERTO_PAGINA}")
    print(f"  Clave / PIN:                {clave}")
    if "audio" in links:
        print(f"  Microfono celular (internet): {links['audio']}/microfono")
    if proceso_audio:
        print(f"  Microfono celular (misma wifi): https://{ip_actual()}:{PUERTO_AUDIO}/microfono")
    print("=" * 66)
    print("  1) Asistencia: conecta los celulares (QR en la pagina) e inicia la sesion.")
    print("  2) Video: pulsa 'Iniciar camara' cuando empiece el examen.")
    print("  Cierra esta ventana para terminar.")
    print()

    abrir_navegador_cuando_este_lista()

    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", os.path.join(RAIZ, "app.py")],
            cwd=RAIZ,
            env={
                **os.environ,
                "SSI_AUDIO_URL": f"https://127.0.0.1:{PUERTO_AUDIO}",
                "SSI_AUDIO_PIN": clave,
                "SSI_BUS_AUDIO": f"wss://127.0.0.1:{PUERTO_AUDIO}/bus?pin={clave}"
            }
        )
    except KeyboardInterrupt:
        print("\nCerrando...")  # Ctrl+C en Linux/macOS
    finally:
        for p in procesos:
            p.terminate()
        if os.path.exists(RUTA_TUNEL):
            os.remove(RUTA_TUNEL)


if __name__ == "__main__":
    main()
