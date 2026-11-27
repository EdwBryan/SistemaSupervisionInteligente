# Sistema de asistencia automatizada por voz – Contexto completo y plan de desarrollo

## 1. Cómo usar este documento

Este documento le da a Claude Code todo el contexto del proyecto y el orden en que debe desarrollarse. Debe leerse junto con otros dos documentos que ya existen:

- `pagina_grabacion_voces.md`: especificación de la página con la que se grabaron las voces de los compañeros (enrolamiento). Ya se usó.
- `modelo_asistencia_voz.md`: especificación del proyecto que entrena, calibra y evalúa el modelo de identificación de voz.

Si hay una contradicción, este documento manda sobre el plan general y los otros dos mandan sobre sus propios detalles. Todo texto de interfaz, mensajes, reportes y documentación debe estar en español neutro (Perú) con tildes y signos correctos. No avanzar de fase sin que se cumplan los criterios de aceptación de la anterior (sección 11).

## 2. Contexto del proyecto

- Es un trabajo del curso de Percepción Computacional de la Universidad Privada Antenor Orrego (UPAO), en Trujillo.
- El aula tiene más de 40 estudiantes.
- Hay dos grupos de trabajo: **audio** (identifica quién responde «presente» para marcar la asistencia) y **video** (detecta cuando una persona usa el celular en clase, en vivo, con la cámara de la laptop).
- El profesor pidió que ambos grupos trabajen de manera conjunta y compartan el equipo: la laptop con su cámara y micrófono, más varios celulares usados como micrófonos adicionales para captar mejor las voces en el aula.
- Quien escribe este documento pertenece al grupo de audio. Este documento cubre el sistema de audio y el punto de unión con video.

## 3. Qué debe hacer el sistema (una clase completa)

1. El profesor abre el panel web en la laptop, elige el curso y pulsa «Iniciar asistencia».
2. Entre 4 y 6 celulares, repartidos por el aula, se conectan a una red WiFi propia del sistema y envían su audio en vivo a la laptop. La laptop también capta con su propio micrófono.
3. El profesor llama a los estudiantes por apellido. El sistema reconoce por voz el apellido que dijo y obtiene los estudiantes que lo llevan (uno o varios): ese conjunto es el «llamado actual».
4. El estudiante responde «presente». El sistema detecta esa respuesta en los audios de los distintos micrófonos, identifica quién habló y decide.
5. El panel marca la asistencia al instante. Si hay duda, resalta el nombre para que el profesor repita la llamada. También se acepta a quien responda sin haber sido llamado, si la confianza es alta. Los estudiantes que no tienen huella de voz aparecen como «sin huella» y el profesor los confirma a mano.
6. Al terminar, el profesor cierra la sesión y la asistencia queda guardada en la laptop. Los audios no se guardan salvo que se active un modo de grabación para pruebas.
7. En paralelo, el grupo de video detecta el uso de celular con la cámara de la misma laptop. Esa función es independiente de la asistencia; solo comparten equipo, reloj y, más adelante, un punto de integración (sección 7).

## 4. Decisiones ya tomadas

| Tema | Decisión |
| --- | --- |
| Entorno | Aula presencial con más de 40 estudiantes |
| Micrófonos | De 4 a 6 celulares conectados en vivo, más el micrófono de la laptop |
| Transmisión | Solo en vivo, sin copia de respaldo en el celular |
| Red | Punto de acceso propio (WiFi creado para el sistema), sin depender de la red de la universidad |
| Equipos | Todo corre en una sola laptop: audio, video y panel |
| Laptop | Windows con tarjeta gráfica NVIDIA, solo la de la demostración conjunta. El desarrollo del módulo de audio se hace en un equipo sin tarjeta dedicada (sección 8.7) |
| Celulares | Del grupo de audio, en soportes o apoyados en mesas; no se usan celulares de compañeros |
| Lista del salón | Existe la lista oficial con los nombres exactos |
| Momento de la asistencia | Al instante, mientras el profesor pasa lista |
| Cómo se sabe a quién se llamó | Reconocimiento por voz del apellido que dice el profesor (llama solo por apellidos y hay varios apellidos repetidos en el salón) |
| Dinámica | Combinada: el nombre llamado sirve de pista, pero se acepta a quien responda sin ser llamado si la confianza es alta |
| Si hay duda | El panel resalta al estudiante para que el profesor repita la llamada |
| Suplantación | Solo biometría de voz; la prueba de vida queda fuera del alcance |
| Panel del profesor | Requisito: ver la lista en vivo y confirmar a mano a los estudiantes sin huella de voz. Las demás funciones son opcionales (sección 8.5) |
| Modelo de voz | Modelo base preentrenado más un clasificador propio entrenado con las voces del grupo |
| Voces de los compañeros | Ya grabadas con la página de enrolamiento (estructura de carpetas de `pagina_grabacion_voces.md`). Grabó más de la mitad del salón; el resto aún no tiene huella de voz |
| Privacidad | Datos biométricos solo en la laptop, con consentimiento; nada se envía a servicios externos |
| Plazo | Sin fecha fija; se avanza por fases en el orden de la sección 11 |
| Costo | Cero: solo software libre y gratuito |

## 5. Qué ya existe

- Las grabaciones de voz de los compañeros, en `datos/grabaciones/sesion1/apellido_nombre/` (archivos `presente_01.wav`, `frase_01.wav`, `nombre_01.wav`, etc., WAV mono de 16 kHz, más `metadatos.json`). Grabó más de la mitad del salón, no todos.
- La especificación del proyecto del modelo (`modelo_asistencia_voz.md`), todavía sin construir.
- La lista oficial del salón, con los nombres exactos.
- Una laptop con Windows y tarjeta gráfica NVIDIA para correr el sistema.
- Aún no existen: el servidor de audio en vivo, la página que convierte un celular en micrófono, el reconocimiento del nombre del profesor, el panel y la integración con video.

## 6. Arquitectura

```
 CELULARES (4 a 6)                      LAPTOP DEL PROFESOR
 página /microfono                      ┌────────────────────────────────────────────────────┐
 envía audio en vivo  ──WiFi propio──►  │ SERVIDOR (Python, FastAPI)                         │
                                        │                                                    │
 MICRÓFONO DE LA LAPTOP ──────────────► │ 1. Entrada de audio: un canal por micrófono        │
                                        │ 2. Detección de voz y segmentación (por canal)     │
                                        │ 3. ¿Profesor o estudiante?                         │
                                        │      profesor ► reconocimiento del nombre          │
                                        │                 ► «llamado actual»                 │
                                        │      estudiante ► verificar «presente»             │
                                        │                 ► identificar (modelo de voz)      │
                                        │ 4. Fusión de los canales                           │
                                        │ 5. Decisión: presente / repetir / sin marca        │
                                        │ 6. Estado de la asistencia + registro de eventos   │
                                        │                                                    │
 CÁMARA DE LA LAPTOP ──► PROGRAMA DE VIDEO ──► eventos «uso_celular» ──► BUS DE EVENTOS ◄──┐ │
                         (grupo de video)                                                 │ │
                                        └──────────────────────────┬─────────────────────┼─┘
                                                                   ▼                     │
                                                      PANEL WEB DEL PROFESOR  ◄──────────┘
                                                      (lista de asistencia en vivo)
```

El servidor, el panel y el programa de video corren en la misma laptop y se comunican por un bus de eventos local (WebSocket). Como comparten computadora, comparten también el reloj, y eso simplifica sincronizar audio y video.

## 7. Integración con el grupo de video

La cámara con micrófono es la de la laptop, y el grupo de video ya la usa en vivo. Lo que se necesita es que ese micrófono también aporte audio al sistema de asistencia, junto con los celulares.

**Propuesta recomendada (el módulo de audio toma el micrófono directamente):**

- La cámara y el micrófono de la laptop son dispositivos distintos para el sistema operativo. El programa de video abre la cámara y el módulo de audio abre el micrófono, sin estorbarse.
- El micrófono de la laptop entra al sistema de audio como un canal más, igual que un celular.
- Así el grupo de video no tiene que enviar audio ni cambiar su programa. Basta con que no bloqueen el acceso al micrófono.

**Alternativa solo si el programa de video ya captura audio** (por ejemplo, con `ffmpeg`): exponer ese audio como un flujo local que el servidor consuma como otro canal. Es más compleja y solo se hace si la propuesta anterior no es posible.

**Punto de unión para compartir resultados:** un bus de eventos local donde ambos módulos publican mensajes con la hora del sistema. El contrato de mensajes está en la sección 9. El panel del profesor puede mostrar, más adelante, las alertas de uso de celular del grupo de video, pero no es un requisito inicial.

**Acuerdos que hay que cerrar con el grupo de video** (también en la sección 14): cómo abren la cámara (para evitar que dos programas la usen a la vez), si publicarán eventos al bus, y si aceptan un panel común.

## 8. Componentes

### 8.1 Modelo de identificación de voz

Se construye exactamente como indica `modelo_asistencia_voz.md`. Notas específicas para este sistema:

- Se entrena con las grabaciones ya hechas y se valida con las tomas reservadas.
- Más adelante hay que añadir una clase `profesor`, con las grabaciones de voz del profesor hechas con la misma página de enrolamiento, para que el sistema distinga su voz de la de los estudiantes. Si el profesor no acepta grabar su voz, se usa una heurística alternativa (sección 13).
- El modelo guardado debe poder usarse desde el servidor en vivo mediante una función simple: recibe un audio y, opcionalmente, una lista de estudiantes candidatos, y devuelve decisión, estudiante, confianza y similitud.
- Solo una parte del salón tiene huella de voz. El sistema debe saber qué estudiantes de la lista oficial están inscritos (los que tienen carpeta en `datos/grabaciones/sesion1/`) y cuáles no. Si el modelo recibe la voz de alguien no inscrito, nunca debe marcar a otra persona, porque eso sería un falso aceptado. Se recomienda una segunda ronda de enrolamiento con la página para quienes faltan; después se vuelve a entrenar y se recalibran los umbrales.
- El dispositivo de cálculo (CPU o tarjeta gráfica) no se fija en el código: se elige con perfiles de ejecución, como se explica en la sección 8.7.

### 8.2 Celulares como micrófonos

Los celulares son del propio grupo de audio y se colocan en soportes o apoyados en mesas, en posiciones fijas del aula, cada uno con su nombre de canal. No se usan celulares de compañeros. Una página web (`/microfono`) convierte cada celular en un micrófono en vivo:

- Quien instala el celular abre la página, escribe el PIN, elige o escribe un nombre de canal (por ejemplo, «frente izquierda», «fondo») y pulsa «Conectar».
- La página captura el audio sin procesar (con `echoCancellation`, `noiseSuppression` y `autoGainControl` desactivados), lo convierte a 16 kHz, mono, y lo envía por WebSocket binario en bloques de 20 a 40 ms.
- Muestra una barra de nivel, el estado de la conexión y mantiene la pantalla encendida (Wake Lock). Si la conexión se corta, se reconecta sola; el audio perdido mientras estuvo desconectado no se recupera.
- No guarda audio en el celular.

**Requisito crítico: el micrófono solo funciona en páginas seguras (`https`).** Con la red propia, los celulares entrarían por una dirección local como `http://192.168.x.x`, y el navegador bloquearía el micrófono. La solución recomendada es servir el sistema con HTTPS local usando un certificado autofirmado (generado con `mkcert` u OpenSSL); el navegador del celular mostrará una advertencia de seguridad que hay que aceptar una vez. **Esto debe probarse en Android (Chrome) y en iPhone (Safari) desde el principio de la Fase 4**, porque de eso depende todo el diseño de transmisión. Si no funciona en algún celular, el plan de respaldo es el túnel `cloudflared` descrito en `pagina_grabacion_voces.md`, a costa de más retraso.

**Red propia:** la laptop o un router portátil crea una red WiFi solo para el sistema (en Windows, la función de «zona con cobertura inalámbrica móvil»). El sistema no necesita internet durante la clase una vez descargados los modelos, así que desconectarse de otras redes no es un problema.

### 8.3 Micrófono de la laptop

El servidor abre directamente el micrófono de la laptop (con la biblioteca `sounddevice`) y lo trata como un canal más, con el mismo formato (16 kHz, mono) y las mismas reglas que los celulares.

### 8.4 Procesamiento en vivo

Para cada canal, de forma continua:

1. **Detección de voz y segmentación.** Se detecta cuándo hay voz y se corta en segmentos (una respuesta corta del estudiante o una frase del profesor). Cada segmento lleva el canal y las horas de inicio y fin según el reloj del servidor.
2. **Clasificación profesor o estudiante.** Con la clase `profesor` del modelo de voz.
3. **Segmentos del profesor: reconocimiento del apellido.** Se transcriben con `faster-whisper`, con el perfil de ejecución activo (sección 8.7): en la laptop con NVIDIA, un modelo más grande en la tarjeta gráfica; en el equipo de desarrollo, un modelo pequeño en la CPU. El texto se normaliza (minúsculas, sin tildes) y se compara con los apellidos de la lista oficial (`estudiantes.csv`) usando similitud aproximada de texto (`rapidfuzz`). El profesor llama solo por apellido y hay apellidos repetidos, así que el resultado es un **conjunto de candidatos**: todos los estudiantes cuyo apellido coincide (primer o segundo apellido). Si la coincidencia supera un umbral configurable, ese conjunto es el «llamado actual»; si no, el panel muestra «llamado no entendido» y las respuestas siguientes se procesan sin pista.
4. **Segmentos de estudiantes: verificación de «presente» e identificación.** Se verifica con el mismo reconocimiento de voz, solo sobre el mejor canal y solo en segmentos cortos, que la palabra dicha sea una respuesta válida (lista configurable: «presente», «aquí», «acá», «sí»). Esto descarta risas, conversaciones y ruido. Luego el modelo de voz identifica al hablante.
5. **Fusión de canales.** Los segmentos de varios canales que se solapan en el tiempo (con una tolerancia configurable) se consideran el mismo evento. Versión inicial: se descartan los canales con voz débil y se combinan las probabilidades de los demás ponderando por la calidad estimada de cada canal (relación señal-ruido medida con el ruido de fondo reciente). Se evalúa si conviene elegir solo el mejor canal.
6. **Decisión.** La regla de `modelo_asistencia_voz.md` (sección 9 de ese documento), aplicada así con apellidos compartidos: si el llamado actual tiene varios candidatos, el modelo compara la voz solo entre ellos; si uno destaca con claridad y confianza alta, se marca; si dos quedan muy parecidos, el resultado es «repetir». Una voz que coincide mejor con alguien fuera del conjunto llamado se trata como «otro estudiante». Si ninguno de los candidatos tiene huella de voz, el sistema no puede verificar y deja el estado «sin huella» para que el profesor confirme a mano. Se agrega una ventana de respuesta configurable: el llamado actual solo vale durante unos segundos tras el apellido; pasado ese tiempo, una respuesta se trata como respuesta sin llamado.
7. **Estado.** Se actualiza el estado de cada estudiante (pendiente, presente, repetir, sin huella) y se publica el cambio al panel y al bus de eventos. Quien nunca recibe marca queda ausente solo al cerrar la sesión.

Objetivo inicial de rendimiento, a ajustar tras medirlo: que el panel marque la respuesta en un par de segundos desde que el estudiante la dice. Registrar siempre el retraso real de cada etapa para poder optimizar.

El **modo manual de respaldo** debe existir siempre: si falla el reconocimiento del nombre, el profesor o un ayudante puede fijar el llamado actual desde el panel con un clic. Ese mismo modo se usa durante las fases iniciales de desarrollo.

### 8.5 Panel web del profesor

Servido por el mismo servidor en la laptop (por ejemplo, `https://localhost:8000/panel`), con actualización en vivo por WebSocket.

**Requisito:** lista en vivo de todos los estudiantes del curso, con su estado (pendiente, presente, repetir, sin huella) y la hora de la marca, más un contador de presentes y pendientes. El estudiante que requiere repetir la llamada se resalta de forma visible, y se muestra el «llamado actual».

**Controles mínimos necesarios para operar:** elegir el curso, iniciar y terminar la sesión, confirmar o corregir a mano la marca de un estudiante (obligatorio para quienes no tienen huella de voz y para corregir errores), y un indicador del estado de los micrófonos (cuántos celulares conectados y su nivel de audio).

**Opcionales, para después:** ver la confianza y el micrófono que lo detectó, exportar la asistencia a Excel, historial de clases anteriores y alertas de uso de celular del grupo de video.

La sesión se guarda en una base de datos local (SQLite) y, al cerrar, como archivo CSV.

### 8.6 Simulador de aula

Un script que envía al servidor archivos de audio ya grabados como si fueran varios celulares conectados en vivo (cada archivo es un canal, con su ritmo en tiempo real). Permite desarrollar y probar el sistema completo sin tener 5 celulares ni un aula llena, y repetir las pruebas las veces necesarias. Acepta un archivo de verdad con quién habló y cuándo, para calcular las métricas automáticamente.

### 8.7 Un solo código para dos equipos: desarrollo sin tarjeta gráfica y demostración con NVIDIA

El módulo de audio se desarrolla en un equipo sin tarjeta dedicada, pero la demostración conjunta corre en una laptop Windows con NVIDIA. La regla es que **el mismo código funcione en los dos equipos y solo cambie un archivo de configuración**.

**Qué usa la tarjeta gráfica.** Solo el trabajo en vivo: el reconocimiento de voz (`faster-whisper`) y el cálculo de las huellas de voz (ECAPA). El entrenamiento del clasificador (scikit-learn) y la preparación de datos corren siempre en la CPU y tardan segundos o pocos minutos; no hace falta la tarjeta para entrenar.

**Perfiles de ejecución** (en `config.yaml`, con `config.local.yaml` para lo propio de cada equipo, que no se sube al repositorio):

| Perfil | Dispositivo | Modelo de reconocimiento de voz | Uso |
| --- | --- | --- | --- |
| `desarrollo` | `cpu` | pequeño (`small`), cuantizado `int8` | Equipo sin tarjeta dedicada; sirve para las Fases 1 a 5 y el simulador |
| `laptop_gpu` | `cuda` | más grande (`medium` o `large-v3`, según el retraso medido), `float16` o `int8_float16` | Laptop con NVIDIA, Fases 6 a 8 |
| `auto` | detecta | elige uno de los dos | Valor por defecto |

**Reglas para el código.**

- No escribir `cuda` ni `cpu` fijos en ningún módulo. Una función única decide el dispositivo a partir del perfil.
- Si se pide `cuda` y no hay tarjeta, o falla su inicialización, el programa vuelve a la CPU con un aviso en español, sin detenerse.
- La salida debe ser equivalente en ambos equipos; solo cambia la velocidad y, con modelos distintos, algo de precisión. Por eso el apellido del profesor debe probarse también con el modelo grande antes de la demostración.
- Las rutas, la lectura de audio y el uso de `ffmpeg` no deben depender del sistema operativo (usar `pathlib`).

**Instalación.**

- En el equipo de desarrollo: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`.
- En la laptop con NVIDIA: instalar `torch` con la versión de CUDA que indique https://pytorch.org/get-started/locally (por ejemplo, el índice `https://download.pytorch.org/whl/cu128`) y tener el controlador de NVIDIA al día.
- `faster-whisper` en tarjeta gráfica necesita CUDA 12 con cuBLAS y cuDNN 9 (con la última versión de `ctranslate2`), y esas bibliotecas deben estar en el `PATH` de Windows. Otras combinaciones exigen versiones antiguas de `ctranslate2`; conviene verificar la documentación de `faster-whisper` al instalar.
- Fijar las mismas versiones de las bibliotecas en los dos equipos con un archivo `requirements.lock`; esto importa también porque el modelo de scikit-learn guardado (`modelo.joblib`) debe poder leerse en ambos.

**Scripts de apoyo.**

- `verificar_entorno.py`: muestra versiones de Python y bibliotecas, si `torch` ve la tarjeta, si `faster-whisper` puede cargar un modelo en `cuda`, si `ffmpeg` está disponible y el perfil elegido. Termina con una lista de problemas y cómo resolverlos.
- `benchmark_rendimiento.py`: mide, con audios de prueba, el tiempo de reconocimiento de voz y de huella por segmento en cada perfil, y recomienda el modelo más grande cuyo retraso quede dentro del límite aceptable.

**Cuándo hacerlo.** Se crean `verificar_entorno.py` y los perfiles en la Fase 1. Una prueba corta en la laptop con NVIDIA debe hacerse **antes de la Fase 6**: copiar el proyecto, `modelo.joblib` y `salidas/modelos_base/`, instalar con el `requirements.lock`, correr `verificar_entorno.py` y `benchmark_rendimiento.py`. Hay que confirmar con el dueño de esa laptop que se puede instalar software (controlador, CUDA, Python) y dejarla lista con anticipación.

## 9. Contrato de eventos con el grupo de video

Mensajes JSON por WebSocket en un bus local (por ejemplo, `ws://localhost:8000/bus`). Todos llevan la hora del sistema en milisegundos desde 1970 (`t`), el módulo que los emite (`fuente`) y un tipo.

Evento del grupo de video (ejemplo):

```json
{"tipo": "video.uso_celular", "fuente": "video", "t": 1790000000000,
 "zona": "fila_3_derecha", "confianza": 0.87}
```

Eventos del módulo de audio (ejemplos):

```json
{"tipo": "audio.llamado", "fuente": "audio", "t": 1790000001200,
 "estudiante": "perez_gomez_ana", "confianza": 0.91}

{"tipo": "audio.asistencia", "fuente": "audio", "t": 1790000003400,
 "estudiante": "perez_gomez_ana", "decision": "presente",
 "confianza": 0.88, "canales": ["fondo", "laptop"]}
```

El campo `zona` y los demás campos del evento de video son una propuesta; el grupo de video puede cambiarlos siempre que lo acuerden con este grupo. Los eventos de video no afectan la asistencia.

## 10. Estructura del repositorio

```
asistencia-voz/
├── docs/                       # estos .md
├── modelo/                     # proyecto del modelo (modelo_asistencia_voz.md)
├── servidor/                   # FastAPI: audio en vivo, procesamiento, bus, API del panel
│   ├── entrada_audio/          # celulares (WebSocket) y micrófono de la laptop
│   ├── procesamiento/          # voz, segmentación, nombre del profesor, fusión, decisión
│   └── bus_eventos/
├── cliente_celular/            # página /microfono
├── panel/                      # panel del profesor
├── grabacion/                  # página de enrolamiento (ya especificada)
├── simulador/                  # simulador de aula
├── integracion_video/          # contrato de eventos y ejemplos para el grupo de video
└── datos/                      # grabaciones, listas y sesiones (fuera de git)
```

El `.gitignore` debe excluir `datos/`, las sesiones guardadas, los audios y los modelos entrenados.

## 11. Fases de desarrollo

| Fase | Qué se construye | Criterio de aceptación |
| --- | --- | --- |
| 1. Modelo | Proyecto del modelo según `modelo_asistencia_voz.md`, entrenado con las voces ya grabadas | `preparar_datos.py` y `entrenar.py` corren; se entrega el reporte de datos (incluida la lista de estudiantes del salón que no tienen voces grabadas) y las métricas de validación; `predecir.py` funciona con un audio; incluye `verificar_entorno.py` y los perfiles de dispositivo de la sección 8.7 |
| 2. Procesamiento y simulador | Segmentación de voz, decisión, fusión de varios canales y simulador de aula con audios pregrabados | Se simula una asistencia con varios canales y se obtienen presentes, repeticiones y métricas; el llamado se puede dar manualmente |
| 3. Panel | Panel web en vivo alimentado por el simulador | El panel muestra la lista cambiando de estado en tiempo real y resalta a quien debe repetir |
| 4. Entrada en vivo | Servidor de audio, página `/microfono` con HTTPS local, micrófono de la laptop y red propia | Al menos 4 celulares y la laptop envían audio al mismo tiempo; la prueba de micrófono con HTTPS funciona en Android y en iPhone; se mide el retraso |
| 5. Apellido del profesor | Clase `profesor` (o su alternativa), reconocimiento del apellido con conjunto de candidatos, llamado actual y verificación de «presente» | El sistema fija el llamado actual a partir de la voz del profesor, resuelve apellidos repetidos con la voz, y el modo manual sigue disponible como respaldo |
| 6. Integración con video | Bus de eventos y prueba conjunta con el programa de video en la misma laptop | Audio y video corren a la vez sin bloquearse entre sí; los eventos de video llegan al bus; el sistema corre en la laptop con NVIDIA con el perfil `laptop_gpu` y se mide su retraso |
| 7. Pruebas en el aula | Grabación de una asistencia real, evaluación y calibración final | Métricas según `modelo_asistencia_voz.md` y mediciones del sistema en vivo (sección 12) |
| 8. Informe y demostración | Documento del proyecto y demo con el profesor y el grupo de video | Demo completa de una asistencia en vivo |

## 12. Pruebas y métricas

- **Modelo** (Fase 1): validación y sesión de prueba, según `modelo_asistencia_voz.md`. Medidas: exactitud de identificación, falsos aceptados, falsos rechazados, repeticiones pedidas y suplantación aceptada.
- **Sistema completo** (Fases 4 a 7): además de lo anterior, medir en una asistencia real:
  - cuántas respuestas se marcan correctamente de extremo a extremo;
  - cuántos nombres del profesor se reconocen bien;
  - retraso entre la respuesta del estudiante y la marca en el panel;
  - resultados por zona del aula y por micrófono, para saber qué celulares aportan más.
- Los audios de la prueba final no se usan para entrenar ni para calibrar. Para esa prueba hay un modo de grabación de sesión que guarda, solo en la laptop y con aviso al grupo, el audio de cada canal, y que está desactivado por defecto.

## 13. Riesgos principales

| Riesgo | Mitigación |
| --- | --- |
| El micrófono del celular no funciona con HTTPS local en algún dispositivo | Probarlo al comenzar la Fase 4; respaldo con túnel `cloudflared` |
| La laptop no aguanta el procesamiento en vivo (varios canales más reconocimiento de voz) | Usar la tarjeta gráfica NVIDIA para el modelo de voz y el reconocimiento de voz, procesar solo el mejor canal para la verificación de «presente», medir el retraso de cada etapa y bajar a un modelo más pequeño si hace falta |
| El reconocimiento del nombre del profesor falla (nombres propios, acento, ruido) | Comparación aproximada con la lista oficial, mensaje «llamado no entendido» y modo manual de respaldo |
| El modelo aprendió «qué celular es» en lugar de «quién habla», porque las voces se grabaron en celulares distintos a los del aula | Aumento de datos con filtros de dispositivo, evaluación por dispositivo y calibración con la sesión 2 |
| Las voces se superponen cuando varios responden a la vez | Fusión por eventos, decisión «repetir» y llamado de uno en uno |
| El profesor no acepta grabar su voz | Heurística alternativa: tratar como profesor los segmentos del canal más cercano a él y reconocer el nombre solo en esos |
| El programa de video bloquea la cámara o el micrófono | Acordar con el grupo de video quién usa qué dispositivo y probar los dos programas juntos al inicio de la Fase 6 |
| La red propia falla o se satura | Pruebas con 5 celulares conectados desde la Fase 4 y un router portátil como alternativa a la zona WiFi de la laptop |
| El sistema funciona en el equipo de desarrollo pero falla en la laptop con NVIDIA (versiones de `torch`, CUDA o cuDNN, o falta de permisos para instalar) | Perfiles de ejecución, `verificar_entorno.py`, `requirements.lock` y una prueba temprana en esa laptop, antes de la Fase 6 |
| Apellidos repetidos: el profesor llama solo por apellido y varios estudiantes lo comparten | El llamado se maneja como conjunto de candidatos y la voz decide entre ellos; si no se distingue, el sistema pide repetir |
| Solo una parte del salón tiene huella de voz | Estado «sin huella» con confirmación manual, segunda ronda de enrolamiento y uso de las voces sin huella como prueba de falsos aceptados |
| Privacidad de la voz del grupo y del profesor | Consentimiento escrito, datos solo en la laptop, audios de la clase no guardados por defecto, borrado a pedido |

## 14. Respuestas recibidas y puntos abiertos

### Respuestas ya dadas

| Tema | Respuesta | Qué implica |
| --- | --- | --- |
| Cómo llama el profesor | Solo apellidos | El llamado es un conjunto de candidatos, y la voz decide entre ellos (sección 8.4) |
| Apellidos repetidos en el salón | Sí, varios (en la lista: Flores 3, Rodriguez 3, Ruiz 2, Torres 2) | Es el caso normal, no la excepción: la decisión debe resolverlo con la voz |
| Voz del profesor | Todavía no se le ha consultado | Hasta tener respuesta, se desarrolla con la alternativa del canal más cercano al profesor |
| Lista oficial del salón | 27 estudiantes | Ya está creada como `estudiantes.csv`; va en `datos/` |
| Laptop | Demostración: Windows con NVIDIA. Desarrollo: equipo sin tarjeta dedicada | Perfiles `desarrollo` y `laptop_gpu` (sección 8.7); la red propia se crea con la zona WiFi de Windows |
| Quién coloca los celulares | Celulares del grupo de audio | Soportes o mesas, en posiciones fijas, cada uno con su nombre de canal |
| Coordinación técnica con video | Aún no han hablado de lo técnico | Pendiente: usar el mensaje sugerido de abajo |
| Parte del salón que grabó su voz | Más de la mitad, no todos | Estado «sin huella» con confirmación manual y una segunda ronda de enrolamiento |
| Fecha de demostración | No hay fecha fija | Se avanza por fases |

### Formato de `estudiantes.csv`

Columnas: `id`, `apellidos`, `nombres`, `apellido1` y `apellido2`, en codificación UTF-8 y ordenado por apellido. El `id` debe ser idéntico al nombre de la carpeta que genera la página de grabación, es decir, apellidos y nombres en minúsculas, sin tildes y con guiones bajos (por ejemplo, `perez_gomez_ana`). Claude Code debe comparar los `id` con las carpetas existentes en `datos/grabaciones/` y reportar dos cosas: los estudiantes de la lista que no tienen carpeta (no tienen huella de voz) y las carpetas que no aparecen en la lista (probable error al escribir el nombre).

### Puntos todavía abiertos

1. Consultar al profesor si acepta grabar su voz, y avisarle que en las pruebas se grabará la clase.
2. Hablar con el grupo de video. Mensaje sugerido:

   > Hola, para integrar nuestros sistemas en la misma laptop necesitamos acordar tres cosas. Primero: ¿con qué lenguaje y herramientas procesan la cámara (por ejemplo, Python con OpenCV)? Segundo: ¿pueden publicar un mensaje JSON por WebSocket cada vez que detecten uso de celular, con la hora, la zona y la confianza? Nosotros les damos el formato exacto. Tercero: ¿aceptan que mostremos sus alertas en el mismo panel del profesor? Además, nuestro sistema abrirá el micrófono de la laptop, así que su programa debería usar solo la cámara.

3. ¿Cómo distingue el profesor a dos estudiantes con el mismo apellido (agrega el nombre o el segundo apellido)? Si lo hace, el reconocimiento puede usarlo para reducir los candidatos.
4. ¿Cuándo y cómo se hace la segunda ronda de enrolamiento para quienes no grabaron su voz?
5. ¿En qué posiciones y con qué soportes se colocarán los celulares? Se define con una prueba en el aula.
6. ¿Se puede instalar software (controlador de NVIDIA, CUDA, Python) en la laptop de la demostración, y de quién es? Hay que confirmarlo y hacer una prueba de instalación antes de la Fase 6.

## 15. Cómo empezar con Claude Code

Colocar este documento y los otros dos en la carpeta `docs/` del proyecto, junto con las grabaciones ya hechas en `datos/grabaciones/sesion1/`, y darle a Claude Code esta instrucción:

> Lee, en este orden, `docs/contexto_sistema_asistencia.md`, `docs/modelo_asistencia_voz.md` y `docs/pagina_grabacion_voces.md`. Empieza únicamente por la Fase 1: construye el proyecto del modelo según `modelo_asistencia_voz.md`. Las grabaciones de los compañeros ya están en `datos/grabaciones/sesion1/` con la estructura que describe la página de grabación, y la lista oficial del salón está en `datos/estudiantes.csv`. Cuando esté construido, ejecuta `preparar_datos.py` y `entrenar.py`, y muéstrame el reporte de datos (incluyendo qué estudiantes de la lista no tienen voces grabadas) y las métricas de validación antes de continuar con la Fase 2.

Después de cada fase, pedirle a Claude Code que verifique los criterios de aceptación de la sección 11 y que explique qué quedó pendiente antes de pasar a la siguiente.
