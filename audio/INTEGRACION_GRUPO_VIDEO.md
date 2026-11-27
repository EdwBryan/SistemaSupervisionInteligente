# Cómo integrar el sistema de video con el de asistencia por voz

Este documento es para el grupo de **video** (detección de uso de celular):
cómo conectar su programa con el sistema de asistencia por voz para que los
dos corran juntos en la misma laptop, durante la demostración en el aula.

No hace falta leer todo el proyecto de asistencia para esto — con este
documento alcanza. Si quieren más contexto, el documento completo está en
`docs/contexto_sistema_asistencia.md` (secciones 7 y 9 son las que hablan
de esta integración).

## 1. La idea en una frase

Los dos sistemas corren **en la misma laptop**, al mismo tiempo, cada uno
con su propio dispositivo (el de audio usa los micrófonos, el de video usa
la cámara), y se avisan cosas entre sí mandando mensajes cortos a un
**bus de eventos** — un WebSocket local al que ambos se conectan. Ningún
sistema controla al otro; el bus solo reenvía lo que cada uno publica.

```
┌─────────────────────┐        ┌───────────────────┐
│  Su programa de      │        │  Sistema de        │
│  video (cámara)       │        │  asistencia (audio)│
└──────────┬───────────┘        └─────────┬──────────┘
           │   publica video.*              │  publica audio.*
           │   y/o escucha audio.*           │  y/o escucha video.*
           └───────────────┬─────────────────┘
                            ▼
                  ws://<ip-laptop>:8443/bus
                     (bus de eventos local)
                            │
                            ▼
                  Panel del profesor (pestaña "Video")
                  ya muestra en vivo lo que publiquen aquí
```

## 2. Lo único que hay que acordar con nosotros

1. **Dispositivos separados**: nuestro sistema abre el **micrófono** de la
   laptop (vía `sounddevice`). Su programa debería usar solo la **cámara**,
   para que ningún sistema bloquee al otro. Si su librería de cámara
   (OpenCV, etc.) también pide acceso al micrófono por defecto, avísennos
   para desactivarlo de su lado.
2. **Mismo equipo, mismo momento**: ambos programas corren a la vez en la
   laptop de la demostración (la que tiene NVIDIA). Eso ya les da el mismo
   reloj del sistema, así que no hace falta sincronizar horas entre los dos.
3. **Formato de sus eventos**: el campo `zona` y los demás datos del evento
   de video son una propuesta nuestra (ver sección 4) — lo pueden cambiar
   si les conviene otro formato, mientras avisen cuál usan.

## 3. Cómo levantar el sistema de asistencia (para probar juntos)

Desde la raíz del proyecto (`PROYECTO PER/`), con Python 3.11+ y las
dependencias de `servidor/requirements.txt` instaladas:

```
python lanzar_servidor.py --pin 1234
```

Esto imprime la URL y el PIN que van a necesitar. El bus queda disponible
en:

```
wss://<ip-de-la-laptop>:8443/bus?pin=1234
```

(`wss://`, no `ws://`, porque el servidor usa HTTPS con un certificado
autofirmado — su cliente WebSocket tiene que aceptar ese certificado sin
validarlo, igual que hace un navegador la primera vez. En Python, eso es
pasarle un `ssl.SSLContext` con `verify_mode = ssl.CERT_NONE`, como en el
ejemplo de la sección 5).

El PIN se manda como parámetro de la URL (`?pin=...`), es el mismo que se
le da a `lanzar_servidor.py`.

## 4. El contrato de mensajes

Mensajes JSON de una sola línea, cada uno con `tipo`, `fuente` (quién lo
manda) y `t` (hora del sistema, en milisegundos desde 1970 — usar
`time.time() * 1000` o `datetime.now().timestamp() * 1000` en Python).

**Lo que ustedes publican**, cada vez que detecten uso de celular:

```json
{"tipo": "video.uso_celular", "fuente": "video", "t": 1790000000000,
 "zona": "fila_3_derecha", "confianza": 0.87}
```

`zona` y `confianza` son una propuesta — si su detección da otros datos
(por ejemplo, coordenadas en vez de una zona con nombre), cámbienlos nomás
y avísennos qué campos van a mandar, para que el panel los muestre bien.

**Lo que nuestro sistema publica** (por si les sirve escucharlo — por
ejemplo, para saber si el profesor está pasando lista en ese momento):

```json
{"tipo": "audio.llamado", "fuente": "audio", "t": 1790000001200,
 "estudiante": "perez_gomez_ana", "confianza": 0.91}

{"tipo": "audio.asistencia", "fuente": "audio", "t": 1790000003400,
 "estudiante": "perez_gomez_ana", "decision": "presente",
 "confianza": 0.88, "canales": ["fondo", "laptop"]}
```

(`audio.llamado` puede traer `candidatos: [...]` en vez de un solo
`estudiante`, cuando el profesor llama un apellido que comparten varios
estudiantes — detalle interno, no debería importarles para la integración.)

Los eventos de video **no afectan la asistencia para nada** — el sistema de
audio no los lee ni los usa en su decisión.

## 5. Ejemplo mínimo en Python

```python
import asyncio
import json
import ssl
import time

import websockets

PIN = "1234"
URL = f"wss://<ip-de-la-laptop>:8443/bus?pin={PIN}"


def contexto_ssl_sin_verificar():
    contexto = ssl.create_default_context()
    contexto.check_hostname = False
    contexto.verify_mode = ssl.CERT_NONE
    return contexto


async def publicar_uso_celular(zona: str, confianza: float):
    async with websockets.connect(URL, ssl=contexto_ssl_sin_verificar()) as conexion:
        evento = {
            "tipo": "video.uso_celular",
            "fuente": "video",
            "t": int(time.time() * 1000),
            "zona": zona,
            "confianza": confianza,
        }
        await conexion.send(json.dumps(evento, ensure_ascii=False))


# Para además escuchar lo que publica el sistema de audio:
async def escuchar_bus():
    async with websockets.connect(URL, ssl=contexto_ssl_sin_verificar()) as conexion:
        async for mensaje in conexion:
            evento = json.loads(mensaje)
            if evento["tipo"].startswith("audio."):
                print("Evento de audio:", evento)


asyncio.run(publicar_uso_celular("fila_3_derecha", 0.87))
```

En Windows, si usan `asyncio` y la conexión se queda colgada sin motivo al
conectar por WebSocket+TLS a `localhost`/`127.0.0.1`, es un problema
conocido del bucle de eventos por defecto (Proactor). Se arregla agregando
esto al principio del programa, antes de cualquier `asyncio.run(...)`:

```python
import sys, asyncio
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
```

## 6. Verificar que están conectados antes de la demostración

Con el servidor de asistencia corriendo, prueben el script de arriba (o el
nuestro, de prueba, que hace lo mismo):

```
python servidor/pruebas/cliente_bus_simulado.py --pin 1234
```

Y abran el panel del profesor en el navegador:

```
https://<ip-de-la-laptop>:8443/panel
```

Entren con el mismo PIN y vayan a la pestaña **"Video"** de la barra
lateral — ahí debería aparecer, en vivo, cada evento `video.*` que
publiquen, con la hora y los campos que manden. Si no aparece nada, revisen
que estén usando `wss://` (no `ws://`), el PIN correcto, y que el mensaje
sea JSON válido en una sola línea de texto (no bytes binarios — el bus de
audio usa WebSocket binario, este es WebSocket de texto).

## 7. Qué no hace falta tocar

- No necesitan nada de `modelo_asistencia/`, `registro_voces/`, ni del
  código de reconocimiento de voz — eso es completamente interno al
  sistema de audio.
- No necesitan instalar `faster-whisper`, `speechbrain`, ni ninguna de las
  dependencias pesadas de audio — solo `websockets` (o el cliente
  WebSocket que ya usen) para hablar con el bus.
- El panel web (`panel/`) ya está armado y ya tiene la pestaña de Video —
  no hace falta que ustedes construyan una interfaz propia, a menos que
  quieran una aparte.

## 8. Dudas que quedan abiertas (del documento original, sección 14)

- Con qué lenguaje/herramientas procesan la cámara — para confirmar que no
  compite por el micrófono.
- Si van a publicar eventos al bus con el formato de arriba, o prefieren
  proponer otro — en ese caso, avisarnos los campos exactos para ajustar
  cómo se muestran en el panel.
- Cómo van a abrir la cámara en la laptop de la demostración (con NVIDIA),
  y si necesitan instalar algo ahí con anticipación.
