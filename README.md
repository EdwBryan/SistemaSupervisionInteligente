# Sistema de Supervisión Inteligente

Sistema de supervisión de exámenes del curso de Percepción. Integra en una sola página web el trabajo de los grupos **AUDIO**, **VIDEO**, **IMAGEN** y **PREDICCIÓN**, conectados por eventos, con **protección de datos personales** (términos y condiciones y rostros difuminados):

```
AUDIO ──lista de asistencia──────────────────────────────────────┐
voz por celular                                                  ▼
VIDEO  ──alerta──▶  IMAGEN  ──imagen mejorada + JSON──▶  PREDICCIÓN
cámara, detección     preprocesamiento, mejora,          alumnos, emociones,
y alarma (5 s)        segmentación, características,     causas, consecuencias,
                      verificación                        riesgo y seguimiento
```

## Estructura

| Carpeta | Grupo | Contenido |
|---|---|---|
| `audio/` | AUDIO | Asistencia por voz: servidor, micrófono del celular, modelo de voz y registro de voces. `audio/voz_examen/`: micrófono de la laptop cruzado con la cámara en la sección Video ([detalle](audio/voz_examen/README.md)) |
| `video/` | VIDEO | Su sistema original: `principal.py`, `modulos/`, modelos y sonido de alarma |
| `imagen/` | IMAGEN | `modulo_imagen/` (procesamiento), calibración y vigilante de alertas |
| `prediccion/` | PREDICCIÓN | Su `backend/` (motor de reglas y modelos entrenados) y el modelo de pose |
| `integracion/` | Integración | Cámara de VIDEO dentro de la página, eventos entre módulos, panel de AUDIO, seguimiento y privacidad |
| `assets/` | Integración | Logo y modelos Haar de rostros (OpenCV 5 ya no los trae) |
| `app.py` | Integración | Página web (Streamlit) con las secciones Asistencia, Video, Imágenes, Predicciones y Privacidad y datos |
| `PRIVACIDAD.md` | Integración | Términos y condiciones, leyes y normas ISO que se muestran en la página |
| `INICIAR.bat` | Integración | Único arranque: instala, abre la página, AUDIO y el link público |
| `INICIAR.sh` | Integración | Lo mismo en Linux/macOS (`./INICIAR.sh --local`: sin link público) |

Cada grupo trabaja **solo en su carpeta**. El código de VIDEO se mantiene sin modificar; la integración se adapta a él desde `integracion/`.

**PREDICCIÓN** está actualizado al commit `44b4de4` de su repositorio (entrega final, fase 13C). Su código solo lleva dos ajustes de integración marcados con `[INTEGRACION]`: el filtro para que una mano o un brazo no cuente como alumno, y la búsqueda de los modelos Haar en `assets/`. El detalle, y cómo volver a actualizarlo, está en [`prediccion/ORIGEN.md`](prediccion/ORIGEN.md).

Repositorios de origen:

- VIDEO: https://github.com/cesarcabanillas1921-bit/SistemaSupervisionExamenes
- IMAGEN: https://github.com/Zudo45/SistemaSupervisionExamenes-Imagen
- PREDICCIÓN: https://github.com/alessandrorr1007-debug/Prediccion_GD

## Ramas

| Rama | Uso |
|---|---|
| `main` | Versión estable, la que se presenta. Siempre debe funcionar |
| `video` | Cambios del grupo VIDEO en prueba |
| `imagen` | Cambios del grupo IMAGEN en prueba |
| `prediccion` | Cambios del grupo PREDICCIÓN en prueba |
| `audio-voz` | Voz en el examen (grupo AUDIO): micrófono de la laptop cruzado con la cámara, en prueba |

Forma de trabajo:

1. Trabajar en la rama del grupo: `git switch imagen` (por ejemplo).
2. Modificar solo la carpeta del grupo y subir los cambios: `git push`.
3. Cuando funcione, abrir un **Pull Request** de la rama hacia `main` en GitHub para que se revise e integre.

## Inicio rápido (Windows)

1. Instalar **Python 3.12** marcando "Add Python to PATH".
2. Descargar el proyecto (`git clone` o **Code → Download ZIP**), descomprimirlo y dar doble clic en **`INICIAR.bat`** (es el único arranque).
   La primera vez instala todo (VIDEO, IMAGEN, PREDICCIÓN y AUDIO): necesita internet y tarda varios minutos.
   En Linux o macOS: `./INICIAR.sh` (el link público necesita `cloudflared` instalado).
3. Se abre la página en `http://localhost:8501`. En la ventana negra salen el **link público**, la **clave/PIN** y los links del micrófono del celular.

### Flujo de la presentación

0. **Términos y condiciones**: al abrir la página se leen y se aceptan (en la laptop hay una casilla más: confirmar que los alumnos fueron informados). Sin aceptar no se puede entrar.
1. **Asistencia (voz)**: escanear el QR con los celulares (datos móviles o cualquier wifi), poner el PIN y un nombre distinto en cada uno. Pulsar **Iniciar asistencia 1**, pasar lista y **Guardar asistencia 1**; luego sale la 2, la 3… y se van sumando. Al reconocer a alguien suena "Confirmado… asistencia registrada". El botón ↻ descarta la toma actual.
2. **Video**: pulsar **Iniciar cámara**. Si un objeto no permitido se ve 5 s, salta la alarma. Con la cámara se abre el micrófono de la laptop: el cuadro **Voz en el examen** toma asistencia por voz, transcribe y cruza la voz con la imagen (hablar con el celular a la vista, voz fuera de cámara, voz ajena o suplantación), y esas alertas siguen el mismo camino hacia IMAGEN y PREDICCIÓN.
3. **Imágenes**: la captura se procesa sola. Se pueden borrar las que no sirvan.
4. **Predicciones**: análisis del alumno. En *Revisión del docente* se elige quién es (lista de Asistencia) y si la alerta era correcta. Abajo, *Seguimiento del alumno* muestra su progreso (😊 aprueba / 😢 jala).
5. **Privacidad y datos**: muestra las leyes y normas que se aplican y cuántos datos hay guardados. Responde a la pregunta de cómo se regula el uso de las imágenes.

- Cada inicio da un link y una clave **nuevos**. Al cerrar la ventana negra, todo se apaga (el link viejo da error 1033).
- Mientras haya celulares conectados, el micrófono de la laptop se pausa solo.

## Voz en el examen (grupo AUDIO): cómo probarlo

Agrega a la sección **Video** el micrófono de la laptop: asistencia por voz, transcripción,
participación y alertas que cruzan la voz con la cámara. No hay pestaña nueva. Detalle completo
en [`audio/voz_examen/README.md`](audio/voz_examen/README.md).

Todo el pipeline de voz también está unido en un solo archivo,
[`audio/voz_examen/pipeline_completo.py`](audio/voz_examen/pipeline_completo.py). Se prueba solo, sin
cámara, con una grabación: `python audio/voz_examen/pipeline_completo.py grabacion.wav` muestra la
transcripción, la asistencia y las alertas, y deja los CSV en `audio/voz_examen/resultados/`.

**Correrlo**

1. Bajar el repositorio: `git clone https://github.com/EdwBryan/SistemaSupervisionInteligente.git`, o **Code → Download ZIP**.
2. Si ya tenían el entorno (`.venv`), instalar lo nuevo una vez:
   - Windows: `.venv\Scripts\python -m pip install -r requisitos.txt`
   - Linux/macOS: `.venv/bin/python -m pip install -r requisitos.txt`

   Si no lo tenían, `INICIAR.bat` (o `./INICIAR.sh`) lo instala todo.
3. Abrir con **`INICIAR.bat`** (Windows) o **`./INICIAR.sh --local`** (Linux/macOS).
   La primera vez, al abrir la página, se descargan los modelos de voz (ECAPA y Whisper,
   ~600 MB, necesita internet). El detector de caras ya viene en el repositorio.

**Probarlo** (en la sección Video)

1. Pulsar **Iniciar cámara**. Debajo de la cámara aparece la barra «Voz durante el examen».
   Si dice «mic sin señal», el sistema está usando otro micrófono: cerrar, elegir el bueno con
   `AUDIO_MIC` (lista: `python -m sounddevice`) y volver a abrir. Por ejemplo, en Windows:
   `set AUDIO_MIC=Micrófono` y luego `INICIAR.bat` en la misma ventana.
2. Frente a la cámara, decir **nombre y apellido + «presente»**. En unos 3 s aparece en
   «Asistencia por voz» del cuadro **Voz en el examen**, con la foto de quien movía la boca.
3. Hablar un rato con el **celular a la vista**: sale la alerta «Voz con teléfono».
   Hablar desde **fuera de la cámara**: «Voz fuera de cámara». Las alertas siguen solas hacia
   IMAGEN y PREDICCIÓN, como las de VIDEO.
4. Al **detener la cámara** se cierran los CSV en `resultados/voz_examen/<fecha_hora>/`
   (transcripción, voces, asistencia, participación y alertas). También se bajan con los
   botones del cuadro.

Sin lista de alumnos (ver *Qué no viene en el repositorio*), igual transcribe y separa las voces, pero quien da
asistencia sale como «Voz 1», «Voz 2»…, porque no hay nombres con qué comparar lo que dice.

`AUDIO_APAGADO=1` deja el video exactamente como antes, sin micrófono.

**Qué cambia fuera de `audio/voz_examen/`**: `integracion/camara_video.py` (abre el micrófono
con la cámara y manda sus alertas por el mismo camino), `integracion/panel_voz.py` (el cuadro,
nuevo), `app.py` (dos llamadas al cuadro y los nombres de las alertas de voz) y `requisitos.txt`.
Además:

- `INICIAR.sh`: arranque para Linux/macOS. `integracion/publicar.py` ahora busca `cloudflared`
  también en el sistema y, si no está, abre la página sin link público.
- `integracion/panel_audio.py`: el medidor usa `st.iframe`, porque con Streamlit nuevo
  `components.html` llenaba la consola de avisos cada segundo.

## Datos y privacidad

Las capturas de las alarmas (`video/alertas/`), los resultados generados (`resultados/`), las **voces grabadas** (`audio/registro_voces/grabaciones/`) y la **lista de alumnos** (`audio/docs/estudiantes.csv`) **no se suben** al repositorio (ver `.gitignore`), porque son datos personales. Quien clone el repositorio debe registrar las voces en su laptop (`audio/registro_voces/`).

- **Términos y condiciones:** al abrir la página hay que aceptarlos (consentimiento según la Ley N.° 29733). Cada aceptación se guarda en `resultados/consentimientos.csv`, sin IP ni nombre.
- **Rostros difuminados:** en la página y en el video en vivo las caras salen borrosas (YOLO pose + Haar). Los modelos analizan la imagen original. Se activa o desactiva en la barra lateral (solo la laptop anfitriona).
- **Sección "Privacidad y datos":** leyes del Perú (Constitución, Código Civil, Ley 29733 y su reglamento D.S. 016-2024-JUS, Ley 31814), normas ISO (27001, 27002, 27701, 29100, 42001) y cómo las cumple el sistema. El texto está en [`PRIVACIDAD.md`](PRIVACIDAD.md).

Código: `integracion/privacidad.py`.

### Qué no viene en el repositorio y cómo crearlo

Las voces y la lista del salón son datos personales: cada quien las crea en su laptop, con las
personas que acepten grabar. Sin ellas la página abre igual: **Video, Imágenes, Predicciones y
la voz de la sección Video funcionan**. Solo la pestaña **Asistencia** (celulares) queda
desactivada y explica qué falta.

| Falta | Para qué | Cómo se crea |
|---|---|---|
| `audio/modelo_asistencia/salidas/modelo.joblib` | Pestaña Asistencia: reconocer quién responde «presente» | Pasos de abajo |
| `audio/modelo_asistencia/datos/estudiantes.csv` | Lista del salón (la usan Asistencia y la voz de Video) | Paso 3 de abajo |
| Modelos de voz ECAPA y Whisper | Voz de la sección Video | Se descargan solos la primera vez |

Crear el modelo de la pestaña Asistencia. Hacen falta **al menos 2 personas**. Usar el Python
del proyecto: `.venv\Scripts\python` en Windows o `.venv/bin/python` en Linux/macOS.

1. Escribir los nombres en `audio/registro_voces/estudiantes.csv` (columna `nombre_completo`,
   uno por fila).
2. Grabar las voces: en `audio/registro_voces/`, `python lanzar.py --pin 4821 --pin-admin 9370`
   (necesita `cloudflared`). Cada persona abre el link en su celular, pone el PIN, elige su
   nombre, acepta el consentimiento y graba las 12 frases (unos 3 minutos).
3. Copiar `audio/registro_voces/grabaciones/sesion1/` a
   `audio/modelo_asistencia/datos/grabaciones/sesion1/`, y crear
   `audio/modelo_asistencia/datos/estudiantes.csv` con las columnas
   `id,apellidos,nombres,apellido1,apellido2`. El `id` va en minúsculas, apellidos y nombres
   unidos con `_`: por ejemplo `perez_gomez_ana_lucia,Perez Gomez,Ana Lucia,Perez,Gomez`.
4. En `audio/modelo_asistencia/`: `python preparar_datos.py` (revisa las grabaciones) y
   `python entrenar.py` (unos minutos; crea `salidas/modelo.joblib`).
5. Volver a abrir con `INICIAR.bat` o `./INICIAR.sh`.

Detalle en [`audio/modelo_asistencia/README.md`](audio/modelo_asistencia/README.md). No se
debe subir nada de esto al repositorio ni compartirlo por otro medio (ZIP, RAR, Drive): el
`.gitignore` ya lo deja fuera.
