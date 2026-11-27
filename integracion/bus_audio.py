# ============================================================
# PUENTE CON EL SISTEMA DE AUDIO (asistencia por voz)
# Cuando VIDEO genera una alarma, se publica un evento en el bus
# del grupo AUDIO (wss://<laptop>:8443/bus?pin=...). Su panel del
# profesor lo muestra en la pestana "Video".
#
# Se activa solo si existe la variable de entorno SSI_BUS_AUDIO, p. ej.:
#   set SSI_BUS_AUDIO=wss://127.0.0.1:8443/bus?pin=1234
# Sin ella no hace nada (la pagina funciona igual sin AUDIO).
# ============================================================

import os
import ssl
import sys
import json
import time
import asyncio
import threading

URL_BUS = os.environ.get("SSI_BUS_AUDIO", "").strip()

# Clase de VIDEO -> tipo de evento del contrato acordado con AUDIO
TIPOS = {"telefono": "video.uso_celular"}


def _contexto_ssl():
    """El servidor de AUDIO usa un certificado autofirmado."""

    contexto = ssl.create_default_context()
    contexto.check_hostname = False
    contexto.verify_mode = ssl.CERT_NONE
    return contexto


async def _enviar(evento):

    import websockets

    async with websockets.connect(URL_BUS, ssl=_contexto_ssl(), open_timeout=5) as conexion:
        await conexion.send(json.dumps(evento, ensure_ascii=False))


def _enviar_en_hilo(evento):

    if sys.platform == "win32":
        bucle = asyncio.SelectorEventLoop()
    else:
        bucle = asyncio.new_event_loop()

    try:
        bucle.run_until_complete(_enviar(evento))
    except Exception as error:
        print(f"[bus_audio] No se pudo publicar en {URL_BUS}: {error}")
    finally:
        bucle.close()


def publicar_alerta(clase, aula=""):
    """
    Publica la alarma de VIDEO en el bus de AUDIO sin frenar la camara.
    """

    if not URL_BUS:
        return

    evento = {
        "tipo": TIPOS.get(clase, "video.objeto_no_permitido"),
        "fuente": "video",
        "t": int(time.time() * 1000),
        "objeto": clase,
        "zona": aula,
        "confianza": 1.0
    }

    threading.Thread(target=_enviar_en_hilo, args=(evento,), daemon=True).start()
