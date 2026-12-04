# Voz en el examen: un solo micrófono, cruzado con la cámara

Grupo AUDIO. El módulo usa **un solo micrófono**: el de la laptop o el de la cámara. Corre dentro
del sistema de video, no en una ventana aparte, y **cruza lo que se oye con lo que ve la cámara**.

- **En la app integrada** (`app.py`, Streamlit), el micrófono se abre junto con la cámara de la
  sección **Video**. Debajo de la cámara aparece la barra «Voz durante el examen» y quién
  habla. Más abajo está el cuadro **Voz en el examen**: asistencia por voz, lo que se dice,
  participación y los CSV. Las alertas de voz entran a la **misma lista de alertas de VIDEO**
  y siguen el mismo camino: captura → IMAGEN → PREDICCIÓN.
- **En `principal.py` de VIDEO** (ventana de OpenCV) se dibuja una franja debajo del video
  con lo mismo.

## Qué hace

| Función | Cómo |
|---|---|
| **Asistencia por voz** | El alumno dice su nombre y «presente». El nombre se reconoce con Whisper y el parecido fonético con la lista del curso. Si hay huellas guardadas, también se confirma la voz. Se guarda una foto de la cara que movía la boca en ese momento. |
| **Quién habla** | Huella de voz ECAPA. Se compara con las huellas guardadas (si hay) y con las voces ya oídas en la sesión. Las voces desconocidas quedan como «Voz 1», «Voz 2»…, y si una de ellas dice luego su nombre, se juntan. |
| **Transcripción** | Whisper en español, turno por turno. |
| **Participación** | Por persona: intervenciones, segundos hablados y palabras. Al cerrar, cada sesión se suma a un resumen general para comparar qué clase o examen tuvo más participación. |
| **Voz + imagen** | La cámara ve las bocas (MediaPipe). Si se oye voz y una cara mueve la boca, esa persona habla: se marca con un recuadro y su nombre. Si se oye voz y ninguna boca visible se mueve, la voz viene **de fuera de la cámara**. |

## Alertas (modo examen)

Cada alerta guarda una captura con `guardar_alerta` de VIDEO, en la misma carpeta y con el
mismo sonido. En la app integrada también pasa por IMAGEN y PREDICCIÓN.

| Alerta | Cuándo |
|---|---|
| `voz_con_telefono` | Alguien habla 2 s con un teléfono a la vista (posible llamada o dictado) |
| `voz_con_audifonos` | Alguien habla 2 s con audífonos a la vista |
| `conversacion` | 5 s de voz dentro de 30 s (los 5 s son `TIEMPO_ALERTA`, el mismo del video). No cuentan la asistencia ni el docente. |
| `voz_fuera_de_camara` | Hay voz (≥ 1 s), pero ninguna cara en cámara mueve la boca |
| `voz_ajena` | Habla una voz que no se parece (< 0.25) a nadie que dio asistencia |
| `suplantacion` | Alguien dice ser X, pero su voz es la huella de otro alumno, o no se parece a la voz con la que X dio asistencia |

Con `AUDIO_MODO=clase`, hablar cuenta como participación y no da las alertas de examen.
La misma alerta no se repite antes de 20 s.

## Salida

Los archivos van a `resultados/voz_examen/<fecha_hora>/` en la app integrada, o a
`audio/voz_examen/resultados/<fecha_hora>/` con `principal.py`:

| Archivo | Contenido |
|---|---|
| `voces.csv` | Una fila por turno de voz: hora_inicio, hora_fin, duracion_s, codigo, hablante, similitud, decision, texto, palabras, dijo_presente, personas_en_camara, caras_en_camara, boca_que_habla, origen (`en_camara` / `fuera_de_camara` / `sin_cara`), objetos_no_permitidos, alerta y procesado_s (lo que tardó en procesarse) |
| `asistencia.csv` | Toda la lista del curso: presente/ausente, hora, cómo (nombre, voz, nombre y voz), similitud y foto |
| `participacion.csv` | Por persona: intervenciones, segundos_hablados, palabras, primera, ultima |
| `alertas_audio.csv` | hora, tipo, detalle y ruta de la captura |
| `transcripcion.txt` | `[hora] hablante: texto` |
| `fotos/` | Foto de asistencia de cada alumno |
| `../resumen_sesiones.csv` | Una fila por sesión: presentes, intervenciones, segundos hablados, palabras y alertas |
| `../participacion_historial.csv` | Una fila por persona y sesión |

`asistencia.csv` y `participacion.csv` se reescriben con cada cambio, así que se pueden leer
mientras el sistema corre. Todo va en UTF-8 con BOM, para que Excel muestre bien las tildes.

## Todo en un solo archivo

`pipeline_completo.py` es la unión de los módulos de esta carpeta (config, captura, voces,
nombres, boca, salida y supervisor) en un solo archivo, para leerlo o mostrarlo de corrido. Se prueba
con una grabación, sin cámara:

```bash
python audio/voz_examen/pipeline_completo.py grabacion.wav
```

Imprime la transcripción, la asistencia y las alertas, y deja los CSV en `resultados/`. La app usa los
módulos; si se cambian, este archivo se vuelve a generar.

## Instalar y usar

App integrada: `INICIAR.bat` ya lo instala todo (`requisitos.txt` incluye
`audio/voz_examen/requisitos.txt`). La primera vez, con internet:

```bash
python -m audio.voz_examen.descargar      # ECAPA y Whisper; el detector de caras ya viene incluido
```

Datos opcionales en `audio/voz_examen/datos/` (no se suben al repositorio porque son datos
personales):

- `alumnos.csv` (`codigo,nombre,apellido1,apellido2`): la lista del curso. Si no está, se usa
  la del sistema de asistencia de AUDIO (`audio/modelo_asistencia/datos/estudiantes.csv`).
- `huellas/huellas.npz` + `huellas/alumnos.json`: huellas de voz del registro de aula-voz.
  Con ellas también se reconoce la voz y se detecta la suplantación.
- `docente.txt`: el código del docente. Su voz no da alertas ni marca asistencia.

Sin estos archivos igual funciona: quien dice su nombre y «presente» queda como referencia de
voz para el resto de la sesión.

## Variables de entorno

| Variable | Para qué |
|---|---|
| `AUDIO_MIC` | Elegir el micrófono por número o por parte del nombre (lista: `python -m sounddevice`) |
| `AUDIO_MODO` | `examen` (por defecto) o `clase` |
| `AUDIO_CURSO` | Nombre del curso o examen, para el resumen entre sesiones |
| `AUDIO_APAGADO=1` | El video corre como antes, sin micrófono |
| `AUDIO_ARCHIVO` | Usar un WAV como si fuera el micrófono (pruebas y demo) |
| `AUDIO_DATOS`, `AUDIO_MODELOS`, `AUDIO_RESULTADOS` | Cambiar las carpetas |
| `AUDIO_WHISPER` | Tamaño de Whisper: `small` (por defecto) o `base` (más rápido en CPU) |
| `AUDIO_BOCA` | Mínimo de movimiento de labios para «habla» (por defecto 0.02) |

## Cómo se une al código de los demás

- App integrada, `integracion/camara_video.py`: crea `SupervisorAudio` al abrir la cámara.
  En cada cuadro llama a `audio.actualizar(frame, detecciones)`; las alertas que devuelve
  pasan por el mismo `_disparar_alerta` de VIDEO. Además usa `audio.dibujar_caras(vista)` y
  cierra el micrófono con la cámara. El cuadro de la página está en `integracion/panel_voz.py`.
- `principal.py` de VIDEO: cuatro llamadas (`SupervisorAudio()`, `actualizar`, `dibujar` y `cerrar`).

El micrófono, la detección de voz, la huella y Whisper corren en hilos aparte. Ningún error del
audio detiene al video: si falta una librería o no hay micrófono, el video sigue y el panel dice
por qué.

## Pruebas

Las pruebas usan las voces del registro de aula-voz. Los nombres no están en el código: se toman
del registro.

```bash
AUDIO_DATOS=<data de aula-voz> python -m audio.voz_examen.pruebas.identidad <data>/registro
python -m audio.voz_examen.pruebas.armar_audio <data>/registro prueba.wav
AUDIO_ARCHIVO=prueba.wav python -m audio.voz_examen.pruebas.simular prueba.json panel.png
python -m audio.voz_examen.pruebas.boca      # boca a 4, 6, 10 y 25 cuadros/s, sin cámara
```

Medido en Linux, solo con CPU (Intel, 12 hilos):

- **Identidad:** 8 de 8 casos bien. Incluye: otro alumno dice ser X (suplantación, con huellas
  y sin ellas), el docente llama a X (no es suplantación), una voz anónima dice luego su nombre.
- **App integrada completa:** asistencia «nombre y voz» con similitud 0.68; `voz_ajena` y
  `conversacion` llegaron a la lista de alertas de VIDEO y las procesaron IMAGEN y PREDICCIÓN.
  Cada turno tarda 3.1–3.8 s en procesarse (incluye esperar 0.4 s de silencio y Whisper
  `small`, ~1.5 s).
- **`principal.py`:** 6.8 cuadros/s sin audio y 5.8 con audio.
- **Boca (simulada):** con la cámara a 6 cuadros/s, quien habla cuenta como «habla» en el 56–78 %
  de los cuadros y quien está callado en el 0 %. Antes, a menos de 10 cuadros/s casi nunca se
  juntaban las muestras y la cara que hablaba no recibía su nombre.

Whisper intenta usar la tarjeta NVIDIA. Si faltan las librerías de CUDA (cuBLAS/cuDNN), sigue
solo en la CPU.

## Lo que falta medir

- **Boca:** el umbral se adapta a cada cara. Mientras no hay voz, aprende cuánto se mueve esa
  boca sola, y «habla» es moverse 2.5 veces más, con un mínimo de 0.02. Si la cámara va lenta,
  usa las últimas 4 muestras (hasta 1.6 s atrás). Si otra persona se sienta en el mismo lugar
  (cara de otro tamaño), empieza sin el nombre de la anterior. **Todavía no se probó
  con una persona real frente a la cámara.** Se revisa con
  `python -m audio.voz_examen.calibrar_boca`: la cara se pone verde cuando cuenta como «habla».
- **Micrófono real de la laptop en el aula**, a la distancia de un alumno.
