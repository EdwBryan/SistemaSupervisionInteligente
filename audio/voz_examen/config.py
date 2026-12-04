"""Parámetros del módulo de audio. Lo que no es valor por defecto de una herramienta está
marcado como elección propia. Casi todo se puede cambiar con variables de entorno."""

import os
from pathlib import Path

CARPETA = Path(__file__).resolve().parent

# Huellas de voz y lista del curso. Por defecto audio/datos/; con AUDIO_DATOS se puede apuntar
# a la carpeta data/ de aula-voz (huellas/huellas.npz, huellas/alumnos.json, alumnos.csv).
DATOS = Path(os.environ.get("AUDIO_DATOS", CARPETA / "datos"))
HUELLAS = DATOS / "huellas"
# La lista del curso: la nuestra (codigo,nombre,apellido1,apellido2) o, en la app integrada, la
# del sistema de asistencia del grupo AUDIO (columnas id / nombre_completo).
ALUMNOS_CSV = next((p for p in (DATOS / "alumnos.csv",
                                CARPETA.parent / "modelo_asistencia" / "datos" / "estudiantes.csv",
                                CARPETA.parent / "docs" / "estudiantes.csv") if p.exists()),
                   DATOS / "alumnos.csv")
DOCENTE_TXT = DATOS / "docente.txt"

# Modelos de ECAPA y Whisper (se descargan solos la primera vez; luego funciona sin internet).
MODELOS = Path(os.environ.get("AUDIO_MODELOS", CARPETA / "modelos"))
MODELO_CARA = CARPETA / "modelos" / "face_landmarker.task"
URL_MODELO_CARA = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                   "face_landmarker/float16/1/face_landmarker.task")

RESULTADOS = Path(os.environ.get("AUDIO_RESULTADOS", CARPETA / "resultados"))

# Micrófono: el del dispositivo (laptop o cámara). AUDIO_MIC = número o parte del nombre.
# AUDIO_ARCHIVO = un WAV que se reproduce como si fuera el micrófono (pruebas y demo).
DISPOSITIVO = os.environ.get("AUDIO_MIC") or None
ARCHIVO = os.environ.get("AUDIO_ARCHIVO") or None

# AUDIO_APAGADO=1: el sistema de video corre como antes, sin micrófono.
APAGADO = os.environ.get("AUDIO_APAGADO", "") not in ("", "0")

# Nombre del curso o examen, solo para el resumen entre sesiones.
CURSO = os.environ.get("AUDIO_CURSO", "")

# «examen»: hablar es sospechoso (alerta de conversación). «clase»: hablar es participar.
MODO = os.environ.get("AUDIO_MODO", "examen")

FS = 16000          # Silero VAD, ECAPA y Whisper trabajan a 16 kHz
BLOQUE = 512        # Silero VAD en vivo pide bloques de 512 muestras (32 ms) a 16 kHz

# Silero VAD: umbral por defecto de la herramienta (0.5) y su histéresis (umbral - 0.15).
VAD_ENTRA = 0.5
VAD_SALE = 0.35
# Elección propia: silencio que cierra un turno, y margen de audio antes de la voz.
SILENCIO_FIN_S = 0.4
MARGEN_S = 0.15
# Elección propia (medida en aula-voz): con menos de 0.5 s de voz la huella ECAPA es poco
# fiable; los turnos largos se cortan a 6 s para identificar sin esperar a que terminen.
SEGMENTO_MIN_S = 0.5
SEGMENTO_MAX_S = 6.0

# Umbrales de voz medidos en aula-voz (reconocimiento/config.py): con el micrófono de la laptop
# a 0.5-1 m la voz propia queda en 0.4-0.7, así que estos valores son conservadores.
UMBRAL_HUELLA = 0.30        # aceptar a un alumno de las huellas guardadas
MARGEN_LIBRE = 0.05         # el mejor le debe ganar al segundo por esto
UMBRAL_LLAMADO = 0.20       # si además dijo su nombre, basta esto
# Elección propia: misma persona dentro de la sesión (mismo micrófono, mismas condiciones).
MISMA_VOZ = 0.45
# Elección propia: por debajo de esto, la voz no es de nadie que dio asistencia → voz ajena.
VOZ_AJENA = 0.25
VOZ_AJENA_MIN_S = 1.5
# Elección propia: dice ser X, X tiene huella guardada y la voz casi no se le parece → no es X.
# (En aula-voz, la voz propia a 1-3 m no bajó de 0.2; entre voces distintas ECAPA da ~0-0.25.)
HUELLA_NO_ES = 0.12

WHISPER = os.environ.get("AUDIO_WHISPER", "small")
# Elección propia: si hay más turnos esperando, los nuevos se identifican pero no se transcriben
# (la cámara y YOLO comparten la CPU; mejor perder un subtítulo que atrasarse minutos).
MAX_COLA_TRANSCRIBIR = 3

# Alertas. TIEMPO_ALERTA es el del sistema de video (5 s) para que todo se sienta igual.
try:
    from configuracion.config import TIEMPO_ALERTA
except Exception:
    TIEMPO_ALERTA = 5
VENTANA_CONVERSACION_S = 30     # elección propia: 5 s de voz dentro de 30 s = conversación
VOZ_CON_OBJETO_S = 2.0          # elección propia: hablar 2 s con el celular/audífonos a la vista
REPETIR_ALERTA_S = 20           # elección propia: la misma alerta no se repite antes de esto

# Boca (elección propia, SIN medir todavía): se mide la apertura de labios (puntos 13-14)
# dividida entre la distancia entre los ojos (33-263), que no cambia al abrir la mandíbula.
# «Mueve la boca» = su variación en BOCA_VENTANA_S supera BOCA_FACTOR veces lo que esa misma
# cara varía cuando no hay voz (se adapta a cada persona y cámara), y nunca menos de BOCA_MIN.
# Ver los valores en vivo: python -m audio.voz_examen.calibrar_boca
BOCA_VENTANA_S = 0.8
BOCA_MIN = float(os.environ.get("AUDIO_BOCA", 0.02))
BOCA_FACTOR = 2.5
# Con la cámara lenta (YOLO en CPU da ~6 cuadros/s) hacen falta más segundos para juntar las
# muestras: se usan al menos BOCA_MUESTRAS, buscándolas hasta BOCA_VENTANA_MAX_S atrás.
BOCA_MUESTRAS = 4
BOCA_VENTANA_MAX_S = 1.6
# Las bocas se analizan a lo más BOCA_MAX_HZ veces por segundo (con la cámara lenta, en cada cuadro).
BOCA_MAX_HZ = 12
# Una cara sigue «visible» este tiempo sin verse (a 6 cuadros/s pasan ~0.17 s entre cuadros).
BOCA_VISIBLE_S = 0.6
# Si el tamaño de la cara cambia más que esto de un cuadro al otro, es otra persona (se
# cambiaron de lugar): se empieza una cara nueva, sin el nombre de la anterior.
BOCA_CAMBIO_TAMANO = 0.35

# Objetos del sistema de video que, junto con voz, son más sospechosos.
OBJETOS_COMUNICACION = {"telefono": "voz_con_telefono", "audifonos": "voz_con_audifonos"}
