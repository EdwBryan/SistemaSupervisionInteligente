# Servidor (procesamiento)

Por ahora solo existe `procesamiento/`, la parte que no depende de tener
celulares conectados en vivo (eso es la Fase 4). Reutiliza el modelo
entrenado en `../modelo_asistencia/` a través de `asistencia.motor.MotorDecision`
— no hay una segunda copia de la regla de decisión en todo el proyecto.

- `segmentacion.py`: detecta tramos de voz en un canal (energía + silencios).
- `fusion.py`: agrupa segmentos de distintos canales que ocurren al mismo
  tiempo, descarta los canales con voz débil y combina los embeddings de
  los demás, ponderando por una relación señal-ruido aproximada.
- `estado_asistencia.py`: pendiente / presente / repetir / sin_huella /
  ausente por estudiante, y el llamado actual (se puede fijar a mano — ese
  modo de respaldo siempre debe existir). Traduce entre el `id` oficial del
  curso y el nombre de carpeta que usa el modelo.
- `procesar.py`: une las tres piezas de arriba en una sola función,
  `procesar_ventana`, que tanto el simulador como el futuro servidor en
  vivo deben llamar.

## Panel web del profesor (Fase 3)

Servido por este mismo servidor en `/panel` (archivos en `../panel/`),
con actualización en vivo por WebSocket (`/ws/panel?pin=...`) — sección 8.5
de contexto_sistema_asistencia.md.

- Pide el PIN (el mismo de `REGISTRO_PIN_VIVO`) y, al conectar, recibe y
  muestra: la lista de todo el curso con su estado (pendiente, presente,
  repetir, sin huella, ausente) y hora de marca, un contador por estado, el
  llamado actual, y el estado de los micrófonos conectados.
- `app.py` empuja el estado de nuevo cada vez que cambia algo (al iniciar o
  terminar la sesión, al fijar un llamado, al confirmar una marca a mano) y,
  de todas formas, en cada ciclo del bucle de procesamiento (cada 1.5 s)
  aunque no haya eventos nuevos, para que los niveles de los micrófonos se
  vean en vivo incluso antes de iniciar la asistencia.
- Controles mínimos de la sección 8.5: iniciar/terminar sesión, y
  confirmar o corregir a mano la marca de cualquier estudiante
  (`POST /api/confirmar`) — obligatorio para quienes están en "sin huella"
  y para corregir errores.
- `asistencia_db.py`: al terminar la sesión, la guarda en SQLite
  (`asistencia.db`) y además la exporta como CSV a `salidas_asistencia/`
  (sección 8.5: "la sesión se guarda en una base de datos local (SQLite) y,
  al cerrar, como archivo CSV"). Ninguno de los dos se sube al repositorio.
- "Elegir el curso" (uno de los controles mínimos de la sección 8.5) se
  simplificó a un nombre fijo en el panel (`NOMBRE_CURSO` en `app.py`): todo
  el proyecto trabaja con un solo curso y una sola lista (`estudiantes.csv`),
  así que no hay nada real que elegir — un selector ahí sería una función
  que nadie necesita todavía.

**Probado en Chrome** (servidor de prueba sin TLS en `127.0.0.1:8000`, ya
que el certificado autofirmado de HTTPS bloquea por completo la
automatización del navegador — en el uso real con HTTPS esto no aplica, el
profesor solo acepta la advertencia una vez como ya se hace en `/microfono`):
entrar con el PIN, iniciar sesión, ver en vivo cómo una respuesta real
(Alexandra, enviada por un celular simulado) pasa de "pendiente" a
"presente" con su hora de marca sin recargar la página, confirmar a mano a
otro estudiante, terminar la sesión (todos los "pendiente" pasan a
"ausente") y confirmar que `asistencia.db` y el CSV en `salidas_asistencia/`
quedaron con las mismas marcas que mostró el panel. También se reconectó
solo tras reiniciar el servidor.

**Bug real encontrado y arreglado con la primera prueba en vivo con celulares
físicos**: `bucle_procesamiento` llamaba a `procesar_ventana` de forma
síncrona dentro del mismo bucle de eventos que atiende el WebSocket del
panel y el de los celulares. Con un solo canal esto no se notaba, pero con
varios celulares reales más el micrófono de la laptop, el reconocimiento de
voz (Whisper en CPU, varios segundos por segmento) podía tardar lo
suficiente como para congelar el servidor entero durante ese rato — el
panel y los celulares dejaban de responder, lo que se sentía como que "la
página se cae" justo al apretar «Iniciar asistencia» (que es cuando el
bucle empieza a procesar audio real por primera vez). Arreglado corriendo
`procesar_ventana` en un hilo aparte con `asyncio.to_thread`; los eventos
para el bus se juntan dentro del hilo y se publican ya de vuelta en el hilo
principal (crear tareas de asyncio desde un hilo sin bucle de eventos propio
no funciona). Verificado: con dos canales reales transcribiendo a la vez,
el servidor siguió respondiendo en milisegundos durante todo el proceso.

## Entrada en vivo (Fase 4)

- `entrada_audio/gestor_canales.py`: acumula el audio que llega de cada
  canal hasta que el bucle de procesamiento lo recoge (thread-safe: los
  celulares llegan por `asyncio`, la laptop por el hilo de `sounddevice`).
- `entrada_audio/microfono_laptop.py`: abre el micrófono de la laptop como
  un canal más.
- `generar_certificado.py`: certificado HTTPS autofirmado para la red local
  (el celular necesita `https://` para poder usar el micrófono).
- `app.py`: la aplicación FastAPI. WebSocket en `/ws/microfono` para los
  celulares (ver `../cliente_celular/`), sirve la página `/microfono`, corre
  el bucle de procesamiento (segmentación + fusión + decisión, cada 1.5 s) y
  expone una API mínima: `POST /api/sesion/iniciar`, `POST /api/sesion/terminar`,
  `POST /api/llamado` (fijar el llamado a mano — el modo de respaldo que
  siempre debe existir), `GET /api/estado`, `GET /api/canales`,
  `GET /api/metricas` (retraso). Todo protegido con el PIN de
  `REGISTRO_PIN_VIVO` (cabecera `X-Pin`, o el mensaje inicial del WebSocket).
- `pruebas/cliente_celular_simulado.py`: simula un celular transmitiendo un
  audio real por WebSocket, para probar el servidor sin tener uno físico.

Para levantarlo: `python ../lanzar_servidor.py --pin 1234` desde la raíz del
proyecto (genera el certificado, abre el micrófono de la laptop y muestra
el enlace y el QR para los celulares).

**Falta por probar con hardware real** (no se puede hacer desde aquí):
celulares físicos conectados a la red WiFi propia, en Android (Chrome) y en
iPhone (Safari), aceptando la advertencia de certificado autofirmado.
Probado y funcionando: el micrófono real de la laptop, la transmisión por
WebSocket con audio real (simulando celulares), la fusión de varios canales
en vivo, y el retraso medido (promedio ~0.5 s en esta máquina). También se
confirmó el comportamiento esperado cuando varias personas responden al
mismo tiempo: el sistema no marca a nadie en vez de adivinar (sección 13 de
`../docs/contexto_sistema_asistencia.md`).

Lo que falta para completar la Fase 4 según el documento original: crear la
red WiFi propia de verdad (es un paso manual en Windows, no de código).
`bus_eventos/` ya está construido — ver la sección de la Fase 6 más abajo.

## Apellido del profesor (Fase 5)

- `procesamiento/reconocimiento_voz.py`: `ReconocedorVoz` (faster-whisper),
  con el dispositivo resuelto por el perfil activo de `config.yaml`
  (`desarrollo`/`laptop_gpu`/`auto`, sección 8.7 del contexto). También
  `es_respuesta_valida`, que descarta risas/conversaciones/ruido antes de
  identificar al hablante.
- `procesamiento/nombre_profesor.py`: compara el apellido transcrito con
  `apellido1`/`apellido2` de `estudiantes.csv` usando similitud aproximada
  (`rapidfuzz`); devuelve el conjunto de candidatos cuando hay apellidos
  repetidos.
- `procesamiento/procesar.py` ahora clasifica cada segmento como profesor o
  estudiante **por canal**: no hay todavía una voz del profesor inscrita
  (sección 14: "todavía no se le ha consultado"), así que se usa la
  heurística de respaldo de la sección 13 — el canal configurado en
  `reconocimiento_nombre.canal_profesor` (por defecto `laptop`) siempre se
  trata como el profesor. Si el reconocimiento de voz no pudo cargarse (por
  ejemplo, falta `faster-whisper`), el servidor sigue funcionando normal:
  el llamado solo se puede fijar a mano con `POST /api/llamado` — el modo
  de respaldo que la sección 8.4 pide que exista siempre.
- `verificar_entorno.py` (de este `servidor/`, distinto al de
  `../modelo_asistencia/`): revisa si faster-whisper puede cargar el modelo
  del perfil activo, rapidfuzz, sounddevice y el micrófono de entrada.

**Verificado con audio real (sin micrófono físico del profesor):** el
reconocimiento transcribió correctamente apellidos simples dichos con
claridad (ej. "Flores"). Dos límites reales encontrados, ambos por la
transcripción en CPU sin tarjeta gráfica:

1. Las grabaciones de enrolamiento dicen *nombre completo* + "presente"
   (no solo el apellido, como diría un profesor real); eso puede hacer que
   el reconocimiento empareje una palabra del nombre con el apellido de
   **otro** estudiante. No es un fallo del sistema en uso real — un
   profesor real diría solo "¡Torres!", no el nombre completo —, pero sí
   importa para cualquier prueba futura: hay que grabar o simular apellidos
   sueltos, no reusar las tomas de enrolamiento tal cual.
2. La verificación de "respuesta válida" puede descartar un "presente" real
   si el modelo pequeño de Whisper lo transcribe mal (palabras sueltas muy
   cortas son su punto débil). Con el perfil `laptop_gpu` (modelo más
   grande) esto debería mejorar bastante; conviene confirmarlo antes de la
   Fase 6.

## Bus de eventos (Fase 6, parte 1 de 2)

- `bus_eventos/bus.py`: `BusEventos`, el relevo de pub/sub del WebSocket
  `/bus` (sección 9 del contexto): lo que manda un cliente conectado se
  reenvía a todos los demás. El grupo de video se conecta ahí para publicar
  sus eventos `video.*` y para recibir los del audio. El panel (Fase 3) no
  usa este bus — tiene su propio WebSocket, `/ws/panel`, más simple porque
  solo necesita recibir — pero podría mostrar ahí las alertas de video más
  adelante (sección 9, opcional).
- El módulo de audio publica directamente desde este mismo proceso, sin
  pasar por un cliente WebSocket propio: `procesamiento/procesar.py` recibe
  un `publicar_evento` opcional y lo llama con el diccionario exacto del
  contrato, una vez por `audio.llamado` (cuando la voz del profesor fija el
  llamado) y una vez por `audio.asistencia` (cada decisión). `app.py` lo
  conecta con `bus.publicar` mediante `asyncio.create_task`, para no
  bloquear el bucle de procesamiento con el envío. El llamado fijado a mano
  (`POST /api/llamado`, el modo de respaldo) también publica `audio.llamado`,
  directamente desde ese endpoint.
- `/bus` pide el mismo PIN que `/ws/microfono` (como parámetro de la URL:
  `wss://.../bus?pin=1234`), porque el servidor escucha en `0.0.0.0` para
  que los celulares lo alcancen por WiFi — el bus queda expuesto en esa
  misma red, aunque el documento lo piense como "local".
- Extensión no documentada en la sección 9: cuando el llamado tiene varios
  candidatos (apellido repetido), `audio.llamado` manda `estudiante: null`
  y agrega `candidatos: [...]` con todos los ids. El contrato original solo
  pensaba en un estudiante; esto queda para acordarlo con el grupo de video
  cuando se hable de la parte técnica (sección 14, pregunta pendiente).
- `pruebas/cliente_bus_simulado.py`: simula al grupo de video — manda un
  `video.uso_celular` de ejemplo y muestra lo que llega del lado de audio.

**Verificado (sin el programa de video real):** el relevo del bus (un
cliente recibe lo que manda otro), la publicación de `audio.asistencia` al
identificar a un estudiante real por voz, y la de `audio.llamado` tanto por
el modo manual como por el camino de voz del profesor (este último probado
con un reconocedor de prueba, no con Whisper real, para no depender de la
misma limitación de transcripción de palabras sueltas ya documentada en la
Fase 5).

## Benchmark de rendimiento (Fase 6, parte 2 de 2 — pendiente de la laptop con NVIDIA)

- `benchmark_rendimiento.py`: mide, con audios de prueba reales, el tiempo
  de ECAPA (huella) y de faster-whisper por segmento en el perfil activo, y
  recomienda el modelo de Whisper más grande que no pase un límite de
  retraso dado (sección 8.7). Probado en el perfil `desarrollo` (CPU):
  ECAPA ~0.4 s, Whisper `small` ~2.8 s por segmento — supera el límite de
  2 s, como ya se sabía por la Fase 5 (el perfil de CPU no está pensado
  para cumplir el retraso en vivo; eso es trabajo del perfil `laptop_gpu`).

## Grabación y evaluación de la sesión real (Fase 7, adelantado)

La Fase 7 ("pruebas en el aula") necesita una asistencia real con el
profesor y los 27 estudiantes — eso no se puede hacer desde aquí. Lo que sí
se construyó y se probó, para que esté listo cuando llegue ese momento
(sección 12 de contexto_sistema_asistencia.md):

- `grabacion_sesion.py`: `GrabadorSesion`. Guarda, solo en esta laptop, el
  audio de cada canal (tal como lo recibe `procesar_ventana`, remuestreado
  a la frecuencia común) y cada evento del bus (`audio.llamado`,
  `audio.asistencia`) con su hora real, en una carpeta con marca de tiempo
  dentro de `grabaciones_sesion/`. **Desactivado por defecto** — se activa
  con `GRABAR_SESION=1` antes de lanzar el servidor, y solo debe prenderse
  con aviso al grupo (como pide la sección 12). Los audios de esta
  grabación nunca se usan para entrenar ni para calibrar: solo sirven para
  evaluar después. Se activa al llamar `POST /api/sesion/iniciar` y se
  cierra (y guarda) al llamar `POST /api/sesion/terminar`.
- `evaluar_sesion_real.py`: toma una carpeta grabada y un CSV de verdad
  (qué pasó realmente, escrito a mano o revisando la grabación: a quién
  llamó el profesor, quién respondió, cuándo, por qué canal y en qué zona
  del aula) y calcula las cuatro medidas que pide la sección 12: aciertos
  de extremo a extremo, apellidos del profesor bien entendidos, retraso
  entre la respuesta real y la marca, y el desglose por zona/canal. Guarda
  el resultado en `reporte_evaluacion.json` dentro de la misma carpeta.

**Probado de punta a punta en este equipo** (con audio real, llamado
manual, sin profesor ni aula real): se grabó una sesión de prueba, quedó el
`.wav` del canal y el `eventos.jsonl` con las horas reales, y
`evaluar_sesion_real.py` con un CSV de verdad escrito a mano calculó
correctamente 1/1 llamados entendidos, 1/1 respuestas correctas y el
retraso real entre la respuesta y la marca.

**Falta para la Fase 7** (necesita el aula real): decidir con tiempo las
zonas del aula y los soportes de los celulares (pregunta abierta de la
sección 14), hacer la asistencia real con aviso y consentimiento del grupo,
escribir el CSV de verdad de esa sesión (a mano o con un video de
referencia) y correr `evaluar_sesion_real.py` sobre lo grabado.

**Falta para terminar la Fase 6** (necesita la laptop con NVIDIA, sección
8.7, y coordinación con el grupo de video, sección 14): copiar el proyecto
a esa laptop, instalar `torch` con CUDA y las bibliotecas de `faster-whisper`
en GPU, correr ahí `verificar_entorno.py` y `benchmark_rendimiento.py` con
el perfil `laptop_gpu` para confirmar que el retraso real baja lo
suficiente, y la prueba conjunta con el programa de video real (que audio y
video no se bloqueen al usar cámara y micrófono a la vez, y que los
eventos `video.*` lleguen al bus desde su programa, no solo desde el
simulador de esta carpeta).
