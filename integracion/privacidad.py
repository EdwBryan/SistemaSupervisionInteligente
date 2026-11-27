# ============================================================
# PRIVACIDAD Y PROTECCION DE DATOS PERSONALES
#  - Terminos y condiciones con consentimiento antes de entrar.
#  - Difuminado de rostros en lo que se MUESTRA (pagina y video en
#    vivo). Los modelos siguen analizando la imagen original.
#  - Seccion "Privacidad y datos" con las leyes y normas ISO.
# Texto legal: PRIVACIDAD.md (una sola fuente para la pagina y el informe).
# ============================================================

import os
import csv
import time
import threading
from datetime import datetime
from functools import lru_cache

import cv2
import numpy as np
import streamlit as st


RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DOCUMENTO = os.path.join(RAIZ, "PRIVACIDAD.md")
RUTA_REGISTRO = os.path.join(RAIZ, "resultados", "consentimientos.csv")
VERSION_TERMINOS = "1.0 (2026-11-26)"

# Ajuste compartido por toda la pagina y el video en vivo. Solo la
# laptop anfitriona lo cambia; por defecto los rostros salen borrosos.
AJUSTES = {"difuminar": True}

MARGEN_ROSTRO = 0.12        # se difumina un poco mas que la cara
REDUCCION_BORROSO = 10      # cuanto mas grande, mas borroso
CONF_PERSONA = 0.35         # YOLO pose: confianza minima de la persona
CONF_PUNTO = 0.30           # confianza minima de nariz/ojos/orejas
CABEZA_VS_CUERPO = 0.22     # tamano minimo de la cabeza respecto al ancho de la persona
ROSTRO_MAXIMO = 0.45        # Haar: se descartan "caras" enormes (falsos positivos)
INTERVALO_VIDEO = 0.25      # en vivo se detecta cada 0,25 s y se reutiliza

# Modelo de pose de PREDICCION (ya viene en el proyecto)
RUTA_POSE = os.path.join(RAIZ, "prediccion", "modelo_ia", "yolo11n-pose.pt")
# OpenCV 5 ya no trae los modelos Haar: van en assets/haarcascades
CARPETA_HAAR = os.path.join(RAIZ, "assets", "haarcascades")

_candado = threading.Lock()
_modelos = {}


def _cargar_cascada(nombre):

    for carpeta in (CARPETA_HAAR, getattr(getattr(cv2, "data", None), "haarcascades", "")):
        ruta = os.path.join(carpeta, nombre)
        if os.path.exists(ruta):
            cascada = cv2.CascadeClassifier(ruta)
            if not cascada.empty():
                return cascada
    return None


def _modelo(nombre):
    """
    Carga perezosa (una sola vez) de YOLO pose y Haar de frente.
    Si un modelo no esta, el difuminado sigue con el otro.
    """

    if nombre not in _modelos:
        if nombre == "pose":
            try:
                from ultralytics import YOLO
                _modelos["pose"] = YOLO(RUTA_POSE) if os.path.exists(RUTA_POSE) else None
            except Exception as error:  # noqa: BLE001
                print(f"[Privacidad] Sin YOLO pose para difuminar: {error}")
                _modelos["pose"] = None
        else:
            _modelos["haar"] = _cargar_cascada("haarcascade_frontalface_default.xml")

    return _modelos[nombre]


# ============================================================
# DIFUMINADO DE ROSTROS
# ============================================================

def _cabezas_por_pose(imagen):
    """
    Cabeza de cada persona a partir de nariz, ojos y orejas (YOLO pose).
    Funciona de frente, de perfil y de lejos, mejor que Haar.
    """

    modelo = _modelo("pose")

    if modelo is None or imagen.ndim != 3:
        return []

    resultado = modelo(imagen, verbose=False, conf=CONF_PERSONA)[0]

    if resultado.keypoints is None:
        return []

    cajas = resultado.boxes.xyxy.cpu().numpy()
    puntos = resultado.keypoints.data.cpu().numpy()
    cabezas = []

    for (bx1, _, bx2, _), kpts in zip(cajas, puntos):

        visibles = [(x, y) for x, y, c in kpts[:5] if c >= CONF_PUNTO]

        if not visibles:
            continue  # de espaldas: no se ve la cara

        xs, ys = [p[0] for p in visibles], [p[1] for p in visibles]
        lado = max(max(xs) - min(xs), max(ys) - min(ys)) * 2.0
        lado = max(lado, (bx2 - bx1) * CABEZA_VS_CUERPO)
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys) - lado * 0.08
        cabezas.append((int(cx - lado / 2), int(cy - lado / 2), int(lado), int(lado)))

    return cabezas


def _rostros_por_haar(imagen):
    """
    Respaldo clasico (Haar de frente) por si YOLO pose no esta.
    """

    cascada = _modelo("haar")

    if cascada is None:
        return []

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    limite = ROSTRO_MAXIMO * imagen.shape[1]

    return [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h in cascada.detectMultiScale(cv2.equalizeHist(gris), scaleFactor=1.1,
                                                   minNeighbors=6, minSize=(24, 24))
        if w <= limite
    ]


def detectar_rostros(imagen):
    """
    Zonas de rostro (x, y, ancho, alto) en pixeles de la imagen.
    """

    with _candado:
        rostros = _cabezas_por_pose(imagen)
        if not rostros:
            rostros = _rostros_por_haar(imagen)

    return rostros


def _aplicar_borroso(imagen, rostros):

    salida = imagen.copy()
    alto, ancho = salida.shape[:2]

    for x, y, w, h in rostros:

        mx, my = int(w * MARGEN_ROSTRO), int(h * MARGEN_ROSTRO)
        x1, y1 = max(0, x - mx), max(0, y - my)
        x2, y2 = min(ancho, x + w + mx), min(alto, y + h + my)
        zona = salida[y1:y2, x1:x2]

        if zona.size == 0:
            continue

        pequena = cv2.resize(zona, (max(1, (x2 - x1) // REDUCCION_BORROSO),
                                    max(1, (y2 - y1) // REDUCCION_BORROSO)),
                             interpolation=cv2.INTER_AREA)
        borrosa = cv2.resize(pequena, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        borrosa = cv2.GaussianBlur(borrosa, (0, 0), max(2, (x2 - x1) // 25))

        # Ovalo suavizado: se ve como una cara borrosa y no como un cuadrado
        mascara = np.zeros(zona.shape[:2], dtype=np.float32)
        cv2.ellipse(mascara, ((x2 - x1) // 2, (y2 - y1) // 2),
                    ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 1.0, -1)
        mascara = cv2.GaussianBlur(mascara, (0, 0), max(1, (x2 - x1) // 12))
        if zona.ndim == 3:
            mascara = mascara[:, :, None]

        salida[y1:y2, x1:x2] = (borrosa * mascara + zona * (1 - mascara)).astype(zona.dtype)

    return salida


def difuminar_rostros(imagen):
    """
    Copia de la imagen con los rostros borrosos (si el ajuste esta activo).
    No modifica la imagen recibida.
    """

    if imagen is None or not AJUSTES["difuminar"]:
        return imagen

    return _aplicar_borroso(imagen, detectar_rostros(imagen))


_video = {"t": 0.0, "rostros": [], "ocupado": False}


def _detectar_en_segundo_plano(fotograma):

    try:
        _video["rostros"] = detectar_rostros(fotograma)
    except Exception as error:  # noqa: BLE001
        print(f"[Privacidad] Error al detectar rostros: {error}")
    finally:
        _video["t"] = time.time()
        _video["ocupado"] = False


def difuminar_video(fotograma):
    """
    Para el video en vivo: la deteccion corre en segundo plano cada
    INTERVALO_VIDEO segundos y cada fotograma usa las ultimas zonas
    (asi la camara no pierde fluidez).
    """

    if not _video["ocupado"] and time.time() - _video["t"] >= INTERVALO_VIDEO:
        _video["ocupado"] = True
        threading.Thread(target=_detectar_en_segundo_plano, args=(fotograma.copy(),),
                         daemon=True).start()

    return _aplicar_borroso(fotograma, _video["rostros"])


@lru_cache(maxsize=48)
def _ruta_para_mostrar(ruta, modificado, difuminar):

    imagen = cv2.imread(ruta)

    if imagen is None:
        return None

    return cv2.cvtColor(difuminar_rostros(imagen) if difuminar else imagen, cv2.COLOR_BGR2RGB)


def para_mostrar(fuente):
    """
    Imagen lista para st.image (RGB) con los rostros difuminados.
    Acepta una ruta o una imagen BGR de OpenCV.
    """

    if isinstance(fuente, str):
        try:
            modificado = os.path.getmtime(fuente)
        except OSError:
            return fuente
        imagen = _ruta_para_mostrar(fuente, modificado, AJUSTES["difuminar"])
        return fuente if imagen is None else imagen

    imagen = difuminar_rostros(fuente)

    return imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)


# ============================================================
# TERMINOS Y CONDICIONES
# ============================================================

def _documento():

    try:
        with open(RUTA_DOCUMENTO, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return "No se encontró PRIVACIDAD.md."


def _secciones():
    """
    PRIVACIDAD.md dividido por sus titulos '## '.
    """

    secciones, titulo, lineas = {}, None, []

    for linea in _documento().splitlines():
        if linea.startswith("## "):
            if titulo:
                secciones[titulo] = "\n".join(lineas).strip()
            titulo, lineas = linea[3:].strip(), []
        elif titulo:
            lineas.append(linea)

    if titulo:
        secciones[titulo] = "\n".join(lineas).strip()

    return secciones


def _registrar_aceptacion(tipo_acceso, confirma_informados):
    """
    Prueba del consentimiento, sin datos personales (ni IP ni nombre).
    """

    os.makedirs(os.path.dirname(RUTA_REGISTRO), exist_ok=True)
    nuevo = not os.path.exists(RUTA_REGISTRO)

    try:
        with open(RUTA_REGISTRO, "a", newline="", encoding="utf-8") as f:
            escritor = csv.writer(f)
            if nuevo:
                escritor.writerow(["fecha_hora", "version_terminos", "acceso", "confirma_personas_informadas"])
            escritor.writerow([datetime.now().isoformat(timespec="seconds"), VERSION_TERMINOS,
                               tipo_acceso, "si" if confirma_informados else "no aplica"])
    except OSError as error:
        st.warning(f"No se pudo guardar el registro de aceptación: {error}")


def pedir_consentimiento(es_anfitrion):
    """
    Pantalla de terminos y condiciones. Sin aceptar no se usa el sistema.
    """

    if st.session_state.get("terminos_ok"):
        return

    _, centro, _ = st.columns([1, 2.2, 1])

    with centro:

        st.markdown("<div style='height:4vh'></div>", unsafe_allow_html=True)
        st.markdown("## :material/gavel: Términos y condiciones")
        st.caption("Sistema de Supervisión Inteligente · proyecto académico de estudiantes · "
                   f"versión {VERSION_TERMINOS}")

        st.info(
            "Este sistema usa **imagen y voz**, que la **Ley N.° 29733** considera **datos sensibles**. "
            "Solo se guarda la foto cuando hay una alerta, todo queda en esta laptop, los rostros se "
            "muestran **difuminados** y ninguna predicción sanciona: siempre la revisa el docente.",
            icon=":material/shield_person:"
        )

        with st.expander("Leer los términos completos, las leyes y las normas ISO", icon=":material/description:"):
            st.markdown(_documento())

        with st.form("consentimiento"):

            acepto = st.checkbox(
                "He leído y **acepto los términos y condiciones**, y autorizo el tratamiento de mis datos "
                "personales (imagen y voz) solo para los fines académicos descritos."
            )

            informados = True

            if es_anfitrion:
                informados = st.checkbox(
                    "Como responsable de la sesión, confirmo que las personas que aparecerán en cámara o "
                    "micrófono **fueron informadas y dieron su consentimiento**."
                )

            if st.form_submit_button("Aceptar y continuar", type="primary", width="stretch",
                                     icon=":material/check_circle:"):

                if acepto and informados:
                    _registrar_aceptacion("local" if es_anfitrion else "remoto", es_anfitrion)
                    st.session_state["terminos_ok"] = True
                    st.rerun()

                st.error("Para continuar marca las casillas de aceptación.")

    st.stop()


# ============================================================
# BARRA LATERAL Y SECCION "PRIVACIDAD Y DATOS"
# ============================================================

def control_difuminado(es_anfitrion):

    if es_anfitrion:
        AJUSTES["difuminar"] = st.toggle(
            "Difuminar rostros", value=AJUSTES["difuminar"],
            help="Protección de datos: las caras salen borrosas en la página y en el video en vivo. "
                 "El análisis usa la imagen original."
        )
    elif AJUSTES["difuminar"]:
        st.caption(":material/blur_on: Rostros difuminados por privacidad")


def _contar_archivos(*partes):

    carpeta = os.path.join(RAIZ, *partes)

    if not os.path.isdir(carpeta):
        return 0

    return sum(len(archivos) for _, _, archivos in os.walk(carpeta))


def _contar_aceptaciones():

    try:
        with open(RUTA_REGISTRO, "r", encoding="utf-8") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def mostrar_modulo_privacidad(es_anfitrion):

    st.markdown("# :material/shield_person: Privacidad y datos")
    st.caption("Cómo regulamos el uso de las imágenes y la voz: leyes del Perú, normas ISO y medidas del sistema.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Capturas de alerta guardadas", _contar_archivos("video", "alertas"))
    m2.metric("Análisis de predicción", _contar_archivos("resultados", "prediccion"))
    m3.metric("Voces registradas", _contar_archivos("resultados", "voces"))
    m4.metric("Aceptaciones de términos", _contar_aceptaciones())

    estado = "activado" if AJUSTES["difuminar"] else "desactivado"
    st.caption(f":material/blur_on: Difuminado de rostros: **{estado}** "
               + ("(se cambia en la barra lateral)." if es_anfitrion else "."))

    secciones = _secciones()

    if not secciones:
        st.markdown(_documento())
        return

    for pestana, contenido in zip(st.tabs(list(secciones)), secciones.values()):
        with pestana:
            st.markdown(contenido)
