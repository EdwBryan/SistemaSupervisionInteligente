# Sistema de Supervisión Inteligente

Sistema de supervisión de exámenes del curso de Percepción. Integra en una sola página web el trabajo de los grupos **VIDEO**, **IMAGEN** y **PREDICCIÓN**, conectados por eventos:

```
VIDEO  ──alerta──▶  IMAGEN  ──imagen mejorada + JSON──▶  PREDICCIÓN
cámara, detección     preprocesamiento, mejora,          alumnos, emociones,
y alarma (5 s)        segmentación, características,     causas, consecuencias
                      verificación                        y riesgo
```

## Estructura

| Carpeta | Grupo | Contenido |
|---|---|---|
| `video/` | VIDEO | Su sistema original: `principal.py`, `modulos/`, modelos y sonido de alarma |
| `imagen/` | IMAGEN | `modulo_imagen/` (procesamiento), calibración y vigilante de alertas |
| `prediccion/` | PREDICCIÓN | Su `backend/` (motor de reglas y modelos entrenados) y el modelo de pose |
| `integracion/` | Integración | Cámara de VIDEO dentro de la página y eventos entre módulos |
| `app.py` | Integración | Página web (Streamlit) con las secciones Video, Imágenes y Predicciones |

Cada grupo trabaja **solo en su carpeta**. El código de VIDEO y de PREDICCIÓN se mantiene sin modificar; la integración se adapta a él desde `integracion/`.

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

Forma de trabajo:

1. Trabajar en la rama del grupo: `git switch imagen` (por ejemplo).
2. Modificar solo la carpeta del grupo y subir los cambios: `git push`.
3. Cuando funcione, abrir un **Pull Request** de la rama hacia `main` en GitHub para que se revise e integre.

## Inicio rápido (Windows)

1. Instalar **Python 3.12** marcando "Add Python to PATH".
2. Descomprimir el proyecto y dar doble clic en **`INICIAR.bat`** (es el único arranque).
   La primera vez instala todo (VIDEO, IMAGEN, PREDICCIÓN y AUDIO): necesita internet y tarda varios minutos.
3. Se abre la página en `http://localhost:8501`. En la ventana negra salen el **link público**, la **clave/PIN** y los links del micrófono del celular.

### Flujo de la presentación

1. **Asistencia (voz)**: escanear el QR con los celulares (datos móviles o cualquier wifi), poner el PIN y un nombre distinto en cada uno. Pulsar **Iniciar asistencia 1**, pasar lista y **Guardar asistencia 1**; luego sale la 2, la 3… y se van sumando. Al reconocer a alguien suena "Confirmado… asistencia registrada". El botón ↻ descarta la toma actual.
2. **Video**: pulsar **Iniciar cámara**. Si un objeto no permitido se ve 5 s, salta la alarma.
3. **Imágenes**: la captura se procesa sola. Se pueden borrar las que no sirvan.
4. **Predicciones**: análisis del alumno. En *Revisión del docente* se elige quién es (lista de Asistencia) y si la alerta era correcta. Abajo, *Seguimiento del alumno* muestra su progreso (😊 aprueba / 😢 jala).

- Cada inicio da un link y una clave **nuevos**. Al cerrar la ventana negra, todo se apaga (el link viejo da error 1033).
- Mientras haya celulares conectados, el micrófono de la laptop se pausa solo.

## Datos y privacidad

Las capturas de las alarmas (`video/alertas/`) y los resultados generados (`resultados/`) **no se suben** al repositorio (ver `.gitignore`).

- **Términos y condiciones:** al abrir la página hay que aceptarlos (consentimiento según la Ley N.° 29733). Cada aceptación se guarda en `resultados/consentimientos.csv`, sin IP ni nombre.
- **Rostros difuminados:** en la página y en el video en vivo las caras salen borrosas (YOLO pose + Haar). Los modelos analizan la imagen original. Se activa o desactiva en la barra lateral (solo la laptop anfitriona).
- **Sección "Privacidad y datos":** leyes del Perú (Constitución, Código Civil, Ley 29733 y su reglamento D.S. 016-2024-JUS, Ley 31814), normas ISO (27001, 27002, 27701, 29100, 42001) y cómo las cumple el sistema. El texto está en [`PRIVACIDAD.md`](PRIVACIDAD.md).

Código: `integracion/privacidad.py`.
