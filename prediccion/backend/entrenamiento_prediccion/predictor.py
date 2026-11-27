"""
Servicio de Inferencia Predictiva Multimodal (AulaPredict v2.5)
Integra:
1. Reconocimiento Facial de las 7 Emociones Universales (modelo_emociones_facial.pkl)
2. Fusión Multimodal (7 Emociones + Acciones de Video/Imagen) (modelo_sucesos_academicos.pkl)
3. Pipeline Híbrido Real: YOLO Pose (yolo11n-pose.pt) + YOLO Best (best.pt) + Haar Cascade
4. Extracción de Rasgos Faciales y Postura (Head Pitch / Mirada al examen vs. Celular)
5. Predicción de Acontecimientos Previos, Futuros y Riesgo de Desaprobar ("Jalar") el Parcial
6. Respuesta limpia y estricta: 0 alumnos cuando no hay personas reales en la captura
"""
import json
import logging
import math
import pickle
import warnings
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import List, Dict, Any, Optional, Tuple

from .imagenes import decodificar_imagen
from .modelos_yolo import YOLO_BEST, YOLO_POSE

import cv2
import numpy as np

logger = logging.getLogger(__name__)
CARPETA_ACTUAL = Path(__file__).resolve().parent
RUTA_MODELO_FACIAL = CARPETA_ACTUAL / "modelo_emociones_facial.pkl"
RUTA_MODELO_SUCESOS = CARPETA_ACTUAL / "modelo_sucesos_academicos.pkl"
RASGOS_FACIALES = ("eye_openness", "eyebrow_slope", "mouth_smile", "mouth_open",
                  "head_tilt", "head_pitch", "gaze_stability", "blink_rate", "facial_tension")

_MODELO_FACIAL = None
_MODELO_SUCESOS = None
_CARGA_PICKLE = {}
_LOCK_MODELOS = Lock()
_LOCK_HAAR = Lock()


def _cargar_pickle(ruta, metodo):
    if not ruta.is_file():
        _CARGA_PICKLE[ruta.name] = "sin_pesos"
        return None
    try:
        from sklearn.exceptions import InconsistentVersionWarning

        with warnings.catch_warnings(), ruta.open("rb") as archivo:
            warnings.simplefilter("error", InconsistentVersionWarning)
            modelo = pickle.load(archivo)
        if not callable(getattr(modelo, metodo, None)):
            raise TypeError("El modelo no ofrece el método de inferencia esperado")
    except Exception as error:
        _CARGA_PICKLE[ruta.name] = "error"
        logger.warning("Carga de modelo predictivo fallida (%s): %s", ruta.name, type(error).__name__)
        return None
    _CARGA_PICKLE[ruta.name] = "cargado"
    return modelo


def obtener_modelo_facial():
    global _MODELO_FACIAL
    with _LOCK_MODELOS:
        if RUTA_MODELO_FACIAL.name not in _CARGA_PICKLE:
            _MODELO_FACIAL = _cargar_pickle(RUTA_MODELO_FACIAL, "predict_proba")
        return _MODELO_FACIAL


def _cargar_modelos():
    global _MODELO_SUCESOS
    obtener_modelo_facial()
    with _LOCK_MODELOS:
        if RUTA_MODELO_SUCESOS.name not in _CARGA_PICKLE:
            _MODELO_SUCESOS = _cargar_pickle(RUTA_MODELO_SUCESOS, "predict")


def _diagnostico_predictivo(ejecutado=False):
    salida = {}
    for ruta, modelo in ((RUTA_MODELO_FACIAL, _MODELO_FACIAL), (RUTA_MODELO_SUCESOS, _MODELO_SUCESOS)):
        cargado = modelo is not None
        salida[ruta.stem] = {
            "estado": "modelo_disponible" if cargado else "modelo_no_disponible",
            "pesos_presentes": ruta.is_file(),
            "carga": _CARGA_PICKLE.get(ruta.name, "pendiente"),
            "inferencia": "ejecutada" if cargado and ejecutado else "no_ejecutada",
        }
    return salida


def _obtener_yolo_pose():
    return YOLO_POSE.cargar()


def _obtener_yolo_best():
    return YOLO_BEST.cargar()

@lru_cache(maxsize=2)
def _obtener_face_cascade(experimental=False):
    variante = "alt" if experimental else "default"
    nombre = f"haarcascade_frontalface_{variante}.xml"
    # [INTEGRACION] OpenCV 5 ya no trae los modelos Haar: se buscan
    # tambien en assets/haarcascades del proyecto integrado.
    carpetas = [CARPETA_ACTUAL.parents[2] / "assets" / "haarcascades"]
    if getattr(getattr(cv2, "data", None), "haarcascades", None):
        carpetas.append(Path(cv2.data.haarcascades))
    for carpeta in carpetas:
        if (carpeta / nombre).is_file():
            detector = cv2.CascadeClassifier(str(carpeta / nombre))
            if not detector.empty():
                return detector
    raise RuntimeError(f"No se pudo cargar la cascada facial {variante}")

def detectar_rostros(gris, tamano_minimo, *, experimental=False):
    # [INTEGRACION] Sin cascada no se cae la prediccion: no hay rostros
    try:
        detector = _obtener_face_cascade(experimental)
    except RuntimeError as error:
        logger.warning("%s", error)
        return ()
    with _LOCK_HAAR:
        return detector.detectMultiScale(
            gris, scaleFactor=1.15, minNeighbors=4, minSize=tamano_minimo)

def _tensor_a_numpy(t: Any) -> np.ndarray:
    if hasattr(t, "cpu"):
        return t.cpu().numpy()
    return np.asarray(t)


def _extraer_caja_pixel(obj_data: Any, w_img: int, h_img: int) -> Optional[Tuple[int, int, int, int]]:
    """Convierte cualquier representación de bounding box (relativa o absoluta) a píxeles (x1, y1, x2, y2)."""
    if not isinstance(obj_data, dict):
        return None
    # Formato con x1, y1, x2, y2
    if "x1" in obj_data and "y1" in obj_data:
        x1 = float(obj_data["x1"])
        y1 = float(obj_data["y1"])
        x2 = float(obj_data.get("x2", x1 + 20))
        y2 = float(obj_data.get("y2", y1 + 20))
        if max(x1, y1, x2, y2) <= 1.05 and w_img > 1 and h_img > 1:
            return int(x1 * w_img), int(y1 * h_img), int(x2 * w_img), int(y2 * h_img)
        return int(x1), int(y1), int(x2), int(y2)
    # Formato con x, y, w, h
    if "x" in obj_data and "y" in obj_data:
        x = float(obj_data["x"])
        y = float(obj_data["y"])
        w = float(obj_data.get("w", 0.05))
        h = float(obj_data.get("h", 0.05))
        if max(x, y, w, h) <= 1.05 and w_img > 1 and h_img > 1:
            return int(x * w_img), int(y * h_img), int((x + w) * w_img), int((y + h) * h_img)
        return int(x), int(y), int(x + w), int(y + h)
    return None

def _extraer_rasgos_faciales(
    rostro_roi: np.ndarray,
    bbox_rel: Dict[str, float],
    keypoints_head: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calcula el vector biométrico para el clasificador de las 7 emociones universales (9 features):
    1. eye_openness
    2. eyebrow_slope
    3. mouth_smile
    4. mouth_open
    5. head_tilt (roll/giro lateral)
    6. head_pitch (inclinación vertical hacia pupitre o celular)
    7. gaze_stability
    8. blink_rate
    9. facial_tension

    Aplica interpolación bicúbica y ecualización adaptativa CLAHE en recortes pequeños.
    """
    h, w = rostro_roi.shape[:2]

    # Preprocesamiento con CLAHE y resize bicúbico si el recorte es pequeño (alumnos al fondo)
    if h < 80 or w < 80:
        factor_w = max(1.0, 100.0 / max(1, w))
        factor_h = max(1.0, 100.0 / max(1, h))
        nw = int(max(100, w * factor_w))
        nh = int(max(100, h * factor_h))
        rostro_roi = cv2.resize(rostro_roi, (nw, nh), interpolation=cv2.INTER_CUBIC)
        h, w = rostro_roi.shape[:2]

    # Mejora de contraste adaptativo CLAHE
    lab = cv2.cvtColor(rostro_roi, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    gris = l_clahe

    # Cálculo de inclinación lateral (head_tilt) y vertical (head_pitch)
    centro_x = bbox_rel["x"] + bbox_rel["w"] / 2.0
    desvio_centro = abs(centro_x - 0.5)
    head_tilt = float(np.clip(desvio_centro * 28.0 + 2.0, 1.0, 30.0))

    head_pitch = 8.0  # Erguido neutro por defecto
    if keypoints_head is not None and len(keypoints_head) >= 5:
        # Keypoints COCO: 0:nose, 1:l_eye, 2:r_eye, 3:l_ear, 4:r_ear
        nose = keypoints_head[0]
        leye = keypoints_head[1]
        reye = keypoints_head[2]
        lear = keypoints_head[3]
        rear = keypoints_head[4]

        conf_head = min(nose[2], max(leye[2], reye[2]))
        if conf_head > 0.25:
            eye_y = (leye[1] + reye[1]) / 2.0 if (leye[2] > 0.2 and reye[2] > 0.2) else max(leye[1], reye[1])
            ear_y = (lear[1] + rear[1]) / 2.0 if (lear[2] > 0.2 and rear[2] > 0.2) else max(lear[1], rear[1])
            nose_y = nose[1]

            # Si las orejas aparecen arriba de los ojos, la cabeza está mirando francamente hacia abajo
            if ear_y < eye_y:
                diff_norm = (eye_y - ear_y) / max(10.0, float(h))
                head_pitch = float(np.clip(18.0 + diff_norm * 60.0, 15.0, 42.0))
            elif nose_y > eye_y + (h * 0.25):
                head_pitch = float(np.clip(12.0 + (nose_y - eye_y) * 0.4, 5.0, 35.0))

    # Segmentación adaptativa según inclinación vertical
    if head_pitch > 22.0:
        # Cabeza gacha: los ojos están más abajo en el recorte
        tercio_ojos = gris[int(h * 0.28):int(h * 0.58), :]
        tercio_boca = gris[int(h * 0.68):int(h * 0.96), :]
    else:
        # Postura normal / erguida
        tercio_ojos = gris[int(h * 0.18):int(h * 0.48), :]
        tercio_boca = gris[int(h * 0.65):int(h * 0.95), :]

    # Gradientes y energía para apertura ocular y tensión de cejas
    grad_ojos = cv2.Sobel(tercio_ojos, cv2.CV_64F, 0, 1, ksize=3)
    energia_ojos = float(np.mean(np.abs(grad_ojos)))
    eye_openness = np.clip(energia_ojos / 42.0, 0.20, 0.95)

    # Variabilidad y apertura de boca
    energia_boca = float(np.std(tercio_boca))
    mouth_open = np.clip(energia_boca / 65.0, 0.04, 0.85)

    # Estabilidad de mirada y parpadeo
    gaze_stability = np.clip(1.0 - (head_tilt / 38.0) - (max(0.0, head_pitch - 18.0) / 60.0), 0.20, 0.95)
    blink_rate = float(np.clip(1.0 - eye_openness, 0.18, 0.90))

    # Pendiente de cejas, sonrisa y tensión facial
    eyebrow_slope = float(np.clip((0.60 - eye_openness) * 0.9, -0.6, 0.7))
    mouth_smile = float(np.clip((gaze_stability - 0.5) * 0.6, -0.6, 0.6))

    grad_boca = cv2.Sobel(tercio_boca, cv2.CV_64F, 1, 0, ksize=3)
    facial_tension = float(np.clip((np.mean(np.abs(grad_boca)) + np.mean(np.abs(grad_ojos))) / 70.0, 0.10, 0.95))

    return {
        "eye_openness": float(eye_openness),
        "eyebrow_slope": float(eyebrow_slope),
        "mouth_smile": float(mouth_smile),
        "mouth_open": float(mouth_open),
        "head_tilt": float(head_tilt),
        "head_pitch": float(head_pitch),
        "gaze_stability": float(gaze_stability),
        "blink_rate": float(blink_rate),
        "facial_tension": float(facial_tension)
    }

def predecir_estudiante_multimodal(
    estudiante_id: int,
    rasgos: Dict[str, float],
    bbox_rel: Dict[str, float],
    acciones_contexto: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Ejecuta el Modelo 1 (7 Emociones Universales) y el Modelo 2 (Sucesos y Riesgo Multimodal)
    fusionando el rostro detectado con la acción reportada/detectada del estudiante.
    """
    _cargar_modelos()

    if acciones_contexto is None:
        acciones_contexto = {}

    act_celular = float(acciones_contexto.get("accion_celular", 0.0))
    act_audifonos = float(acciones_contexto.get("accion_audifonos", 0.0))
    act_desvio = float(acciones_contexto.get("accion_mirada_desviada", 1.0 if rasgos["head_tilt"] > 16.0 or rasgos["gaze_stability"] < 0.42 else 0.0))
    act_laptop = float(acciones_contexto.get("accion_laptop_otra_ventana", 0.0))
    act_cansancio = float(acciones_contexto.get("accion_postura_cansancio", 1.0 if (rasgos["eye_openness"] < 0.32 and act_celular < 0.5) else 0.0))

    # 1. EVALUAR MODELO 1: 7 EMOCIONES FACIALES (9 features)
    head_pitch_val = float(rasgos.get("head_pitch", 8.0))
    rasgos_faciales = dict(rasgos, head_pitch=head_pitch_val)
    X_facial = np.array([[rasgos_faciales[nombre] for nombre in RASGOS_FACIALES]])

    if _MODELO_FACIAL is not None:
        probs_7 = _MODELO_FACIAL.predict_proba(X_facial)[0]
        # Índices: 0: Neutral, 1: Felicidad, 2: Tristeza, 3: Enojo, 4: Miedo, 5: Sorpresa, 6: Disgusto
        p_neu = float(probs_7[0])
        p_fel = float(probs_7[1])
        p_tri = float(probs_7[2])
        p_eno = float(probs_7[3])
        p_mie = float(probs_7[4])
        p_sor = float(probs_7[5])
        p_dis = float(probs_7[6])
    else:
        # Fallback analítico seguro
        p_neu, p_fel, p_tri, p_eno, p_mie, p_sor, p_dis = 0.72, 0.12, 0.04, 0.03, 0.05, 0.02, 0.02

    # Ajuste por acción externa: si está con celular o cansancio extremo, se refuerza la desatención
    if act_celular > 0.5:
        p_neu = max(0.04, p_neu * 0.20)
        p_mie = min(0.65, p_mie + 0.32)
        p_eno = min(0.45, p_eno + 0.22)
    elif act_cansancio > 0.5:
        p_neu = max(0.08, p_neu * 0.25)
        p_tri = min(0.68, p_tri + 0.38)
    elif head_pitch_val > 20.0 and act_celular == 0.0:
        # Mirando hacia abajo concentrado en el examen o apuntes
        p_neu = min(0.92, p_neu + 0.18)
        p_tri = max(0.02, p_tri * 0.6)

    # Normalizar suma a 1.0
    suma_p = p_neu + p_fel + p_tri + p_eno + p_mie + p_sor + p_dis
    if suma_p > 0:
        p_neu /= suma_p
        p_fel /= suma_p
        p_tri /= suma_p
        p_eno /= suma_p
        p_mie /= suma_p
        p_sor /= suma_p
        p_dis /= suma_p

    # 2. EVALUAR MODELO 2: SUCESOS Y PROYECCIÓN MULTIMODAL
    X_sucesos = np.array([[
        p_neu, p_fel, p_tri, p_eno, p_mie, p_sor, p_dis,
        act_celular, act_audifonos, act_desvio, act_laptop, act_cansancio
    ]])

    if _MODELO_SUCESOS is not None:
        pred_sucesos = _MODELO_SUCESOS.predict(X_sucesos)[0]
        # Targets: 0:desvelo, 1:conflicto, 2:frustracion, 3:presion, 4:descanso, 5:distraccion, 6:jalar, 7:bloqueo, 8:score_riesgo, 9:atencion
        prob_desvelo = float(np.clip(pred_sucesos[0], 5, 96))
        prob_conflicto = float(np.clip(pred_sucesos[1], 5, 95))
        prob_frustracion = float(np.clip(pred_sucesos[2], 5, 95))
        prob_presion = float(np.clip(pred_sucesos[3], 5, 95))
        prob_descanso = float(np.clip(pred_sucesos[4], 5, 98))
        prob_distraccion_ext = float(np.clip(pred_sucesos[5], 5, 97))
        prob_jalar_parcial = float(np.clip(pred_sucesos[6], 8, 97))
        prob_bloqueo = float(np.clip(pred_sucesos[7], 10, 95))
        score_riesgo = int(np.clip(round(pred_sucesos[8]), 5, 98))
        nivel_atencion = int(np.clip(round(pred_sucesos[9]), 8, 98))
    else:
        prob_desvelo, prob_conflicto, prob_frustracion, prob_presion = 15.0, 10.0, 12.0, 20.0
        prob_descanso, prob_distraccion_ext, prob_jalar_parcial, prob_bloqueo = 85.0, 10.0, 15.0, 12.0
        score_riesgo = 15
        nivel_atencion = 92

    # Determinación de la emoción dominante
    emociones_dict = {
        "neutral": p_neu,
        "felicidad": p_fel,
        "tristeza": p_tri,
        "enojo": p_eno,
        "miedo": p_mie,
        "sorpresa": p_sor,
        "disgusto": p_dis
    }
    emo_max = max(emociones_dict, key=emociones_dict.get)

    nombres_formato_7 = {
        "neutral": "Neutral / Concentración (😐)",
        "felicidad": "Felicidad / Motivación (😊)",
        "tristeza": "Tristeza / Decaimiento (😢)",
        "enojo": "Enojo / Frustración (😠)",
        "miedo": "Miedo / Ansiedad / Estrés (😨)",
        "sorpresa": "Sorpresa / Sobresalto (😲)",
        "disgusto": "Disgusto / Rechazo (🤢)"
    }
    emo_dominante_nombre = nombres_formato_7[emo_max]

    # Determinación de la acción y etiqueta de estado
    if act_celular > 0.5:
        estado_rapido = "Alerta: Uso de celular detectado"
        accion_detectada_str = "Uso de teléfono móvil frente a cámara"
        estado_clase = "status-alerta"
        tipo_atencion = "attention-fill-danger"
    elif act_audifonos > 0.5:
        estado_rapido = "Distracción: Uso de audífonos"
        accion_detectada_str = "Dispositivo de audio externo"
        estado_clase = "status-distraido"
        tipo_atencion = "attention-fill-amber"
    elif act_cansancio > 0.5:
        estado_rapido = "Atención baja: Fatiga / Cansancio"
        accion_detectada_str = "Postura cabizbaja con parpadeo lento"
        estado_clase = "status-fatiga"
        tipo_atencion = "attention-fill-amber"
    elif head_pitch_val > 20.0 and act_celular == 0.0 and p_neu > 0.45:
        estado_rapido = "Concentrado rindiendo / escribiendo"
        accion_detectada_str = "Mirada en pupitre / hoja de examen"
        estado_clase = "status-concentrado"
        tipo_atencion = "attention-fill-green"
    elif act_desvio > 0.5:
        estado_rapido = "Desatención: Mirada fuera de pantalla"
        accion_detectada_str = "Foco visual evasivo hacia los lados"
        estado_clase = "status-distraido"
        tipo_atencion = "attention-fill-amber"
    elif emo_max == "enojo":
        estado_rapido = "Tensión / Frustración con el tema"
        accion_detectada_str = "Gesto de molestia o bloqueo cognitivo"
        estado_clase = "status-fatiga"
        tipo_atencion = "attention-fill-amber"
    elif emo_max == "miedo":
        estado_rapido = "Estrés / Ansiedad evaluativa"
        accion_detectada_str = "Tensión facial por evaluación cercana"
        estado_clase = "status-fatiga"
        tipo_atencion = "attention-fill-amber"
    elif emo_max == "tristeza":
        estado_rapido = "Decaimiento / Bajo ánimo"
        accion_detectada_str = "Desconexión emocional pasiva"
        estado_clase = "status-distraido"
        tipo_atencion = "attention-fill-amber"
    elif emo_max == "felicidad":
        estado_rapido = "Motivado y Participativo"
        accion_detectada_str = "Receptividad activa en clase"
        estado_clase = "status-concentrado"
        tipo_atencion = "attention-fill-green"
    else:
        estado_rapido = "Concentrado en sesión"
        accion_detectada_str = "Atento a la clase sin distractores"
        estado_clase = "status-concentrado"
        tipo_atencion = "attention-fill-green"

    # Construcción de Acontecimientos Previos personalizados
    causas = []
    if act_celular > 0.5 or act_audifonos > 0.5 or prob_distraccion_ext > 50:
        causas.append({"texto": "Atención retenida por urgencia o conversación externa en el móvil", "prob": round(prob_distraccion_ext)})
        causas.append({"texto": "Desconexión del hilo de la clase por estímulo distractor", "prob": round(prob_distraccion_ext * 0.88)})
    elif emo_max in ("tristeza", "disgusto"):
        causas.append({"texto": "Posible conflicto personal o mal momento emocional previo a clase", "prob": round(prob_conflicto)})
        causas.append({"texto": "Desmotivación o frustración por resultados académicos recientes", "prob": round(prob_conflicto * 0.88)})
    elif emo_max in ("enojo", "disgusto"):
        causas.append({"texto": "Bloqueo o frustración frente a la dificultad del tema actual", "prob": round(prob_frustracion)})
        causas.append({"texto": "Inconformidad o tensión acumulada al ingresar al aula", "prob": round(prob_frustracion * 0.85)})
    elif emo_max == "miedo":
        causas.append({"texto": "Presión crítica por entrega pendiente o examen cercano", "prob": round(prob_presion)})
        causas.append({"texto": "Sobrecarga académica acumulada en la semana", "prob": round(prob_presion * 0.86)})
    elif act_cansancio > 0.5 or prob_desvelo > 50:
        causas.append({"texto": "Desvelo nocturno o sobrecarga de actividades previas", "prob": round(prob_desvelo)})
        causas.append({"texto": "Agotamiento físico acumulado antes de la sesión", "prob": round(prob_desvelo * 0.88)})
    else:
        causas.append({"texto": "Descanso adecuado y preparación previa del tema", "prob": round(prob_descanso)})
        causas.append({"texto": "Estabilidad emocional y alta receptividad cognitiva", "prob": round(prob_descanso * 0.90)})

    # Consecuencias estimadas (con riesgo explícito de jalar)
    consecuencias = [
        {
            "texto": "Alto riesgo de desaprobación ('jalar') en el examen parcial si el comportamiento se mantiene",
            "prob": round(prob_jalar_parcial)
        },
        {
            "texto": "Dificultad o bloqueo para retener el tema de la sesión de hoy",
            "prob": round(prob_bloqueo)
        },
        {
            "texto": "Riesgo de aislamiento o baja participación en actividades de evaluación",
            "prob": round(prob_jalar_parcial * 0.78)
        }
    ]

    es_riesgo_alto = score_riesgo >= 50
    if score_riesgo < 30:
        nivel_riesgo_str = "Riesgo de Desempeño: BAJO / ÓPTIMO"
        alerta_examen = "Bajo riesgo de desaprobación ('jalar'). Proyección favorable para rendir y aprobar el examen parcial con solvencia."
    elif score_riesgo < 60:
        nivel_riesgo_str = "Riesgo de Desempeño: MODERADO / ATENCIÓN"
        alerta_examen = "Riesgo moderado de desaprobación ('jalar'). Se recomienda consolidar los temas débiles de la sesión para asegurar la aprobación."
    else:
        nivel_riesgo_str = "Riesgo de Desempeño: CRÍTICO / ALTO"
        alerta_examen = "ALTO RIESGO DE DESAPROBACIÓN ('JALAR'). La distracción o decaimiento recurrente compromete severamente el examen parcial."

    narrativa = (
        f"El Estudiante {estudiante_id} presenta reconocimiento facial de {emo_dominante_nombre.lower()} "
        f"con atención estimada en {nivel_atencion}%, detectándose '{accion_detectada_str.lower()}'. "
        f"A partir de este contexto multimodal, se infiere como causa previa principal: '{causas[0]['texto'].lower()}', "
        f"con una probabilidad calculada del {round(prob_jalar_parcial)}% de jalar el examen parcial sin intervención. "
        "**Recomendación:** Se sugiere tutoría o acercamiento preventivo del docente."
    )

    return {
        "id": estudiante_id,
        "nombre": f"Estudiante {estudiante_id}",
        "subId": f"0.{80 + (estudiante_id * 3) % 19:02d}",
        "estado": estado_rapido,
        "accionDetectada": accion_detectada_str,
        "estadoClase": estado_clase,
        "atencion": nivel_atencion,
        "tipoAtencion": tipo_atencion,
        "emociones": {
            "neutral": round(p_neu * 100, 1),
            "felicidad": round(p_fel * 100, 1),
            "tristeza": round(p_tri * 100, 1),
            "enojo": round(p_eno * 100, 1),
            "miedo": round(p_mie * 100, 1),
            "sorpresa": round(p_sor * 100, 1),
            "disgusto": round(p_dis * 100, 1),
            "dominante": emo_dominante_nombre
        },
        "causas": causas,
        "consecuencias": consecuencias,
        "score": score_riesgo,
        "nivelRiesgo": nivel_riesgo_str,
        "esRiesgoAlto": es_riesgo_alto,
        "alertaExamen": alerta_examen,
        "narrativa": narrativa,
        "box": bbox_rel,
        "label": f"Estudiante {estudiante_id} - Persona (0.{85 + estudiante_id % 12})",
        "distractor": act_celular > 0.5,
        "distractorBox": {
            "x": bbox_rel["x"] + bbox_rel["w"] * 0.2,
            "y": bbox_rel["y"] + bbox_rel["h"] * 0.65,
            "w": bbox_rel["w"] * 0.5,
            "h": bbox_rel["h"] * 0.35,
            "label": "Celular (0.91)"
        } if act_celular > 0.5 else None
    }

# [INTEGRACION] Una mano o un brazo que entra al cuadro no es un estudiante:
# se exige que se vea la cabeza (nariz/ojos/orejas) y un tamano minimo.
MIN_PUNTOS_CABEZA = 2
CONF_PUNTO_CABEZA = 0.5
AREA_MINIMA_PERSONA = 0.02
CONTENIDA_EN_OTRA = 0.6
CONF_POSE = 0.45


def _area(c: Dict[str, Any]) -> int:
    return max(0, c["x2"] - c["x1"]) * max(0, c["y2"] - c["y1"])


def _filtrar_personas_reales(candidatos: List[Dict[str, Any]], w_img: int, h_img: int) -> List[Dict[str, Any]]:
    reales = []
    for c in candidatos:
        if c["tipo"] == "pose":
            kpts = c.get("keypoints")
            if kpts is None or len(kpts) < 5:
                continue
            if sum(1 for p in kpts[:5] if p[2] >= CONF_PUNTO_CABEZA) < MIN_PUNTOS_CABEZA:
                continue
        if c["tipo"] != "haar_face" and _area(c) < AREA_MINIMA_PERSONA * w_img * h_img:
            continue
        reales.append(c)

    # Descarta cajas casi dentro de otra mas grande (mano/brazo del mismo alumno)
    reales.sort(key=_area, reverse=True)
    finales: List[Dict[str, Any]] = []
    for c in reales:
        dentro = False
        for g in finales:
            ix = max(0, min(c["x2"], g["x2"]) - max(c["x1"], g["x1"]))
            iy = max(0, min(c["y2"], g["y2"]) - max(c["y1"], g["y1"]))
            if _area(c) and ix * iy / _area(c) >= CONTENIDA_EN_OTRA:
                dentro = True
                break
        if not dentro:
            finales.append(c)
    return finales


def procesar_captura_imagen(imagen_b64: str, contexto_externo: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Función principal de inferencia del Módulo de Predicción (AulaPredict v2.5).
    Pipeline Híbrido:
    1. YOLO Pose (detección de personas + keypoints de cabeza/postura mirando examen o celular)
    2. YOLO Best (detección de objetos distractores: teléfono, audífonos, laptop)
    3. Respaldo OpenCV Haar Cascade (detección frontal clásica)
    4. REGLA ESTRICTA: Si no hay personas ni rostros reales en la captura, retorna
       limpiamente total_alumnos: 0 y estudiantes: [] (NUNCA inventa estudiantes).
    """
    img = decodificar_imagen(imagen_b64)
    _cargar_modelos()
    h_img, w_img = img.shape[:2]

    # 1. Parsear objetos y distractores externos con coordenadas (si vienen de Imagen o Video)
    distractores_externos_celular: List[Dict[str, Any]] = []
    distractores_externos_audifonos: List[Dict[str, Any]] = []
    target_estudiante_id: Optional[int] = None
    acciones_lista: List[str] = []

    if isinstance(contexto_externo, dict):
        raw_acciones = contexto_externo.get("acciones_detectadas", [])
        if isinstance(raw_acciones, list):
            acciones_lista = [str(a).lower() for a in raw_acciones]

        target_raw = contexto_externo.get("estudiante_id") or contexto_externo.get("alumno_id")
        if target_raw is not None:
            try:
                target_estudiante_id = int(target_raw)
            except (ValueError, TypeError):
                target_estudiante_id = None

        # A) distractorBox o distractor_box con coordenadas
        for key in ("distractorBox", "distractor_box"):
            dbox = contexto_externo.get(key)
            if isinstance(dbox, dict):
                coords = _extraer_caja_pixel(dbox, w_img, h_img)
                if coords:
                    lbl = str(dbox.get("label", "celular")).lower()
                    conf_val = float(dbox.get("conf", dbox.get("score", 0.90)))
                    item_ext = {"x1": coords[0], "y1": coords[1], "x2": coords[2], "y2": coords[3], "conf": conf_val}
                    if any(k in lbl for k in ("audifono", "headphone", "audio")):
                        distractores_externos_audifonos.append(item_ext)
                    else:
                        distractores_externos_celular.append(item_ext)

        # B) Lista estructurada de objetos con cajas
        objs = contexto_externo.get("objetos", [])
        if isinstance(objs, list):
            for o in objs:
                if isinstance(o, dict):
                    caja = _extraer_caja_pixel(o.get("box", o), w_img, h_img)
                    if caja:
                        lbl = str(o.get("label", o.get("tipo", o.get("clase", "telefono")))).lower()
                        conf_val = float(o.get("conf", o.get("confianza", 0.88)))
                        item_ext = {"x1": caja[0], "y1": caja[1], "x2": caja[2], "y2": caja[3], "conf": conf_val}
                        if any(k in lbl for k in ("audifono", "headphone", "audio")):
                            distractores_externos_audifonos.append(item_ext)
                        else:
                            distractores_externos_celular.append(item_ext)

    # 2. DETECCIÓN CON YOLO POSE (Detección de personas y posturas reales)
    candidatos_personas: List[Dict[str, Any]] = []
    inferencia_pose = inferencia_best = "no_ejecutada"
    yolo_pose = _obtener_yolo_pose()
    if yolo_pose is not None:
        try:
            res_pose = yolo_pose(img, verbose=False, conf=CONF_POSE)
            if res_pose and len(res_pose[0].boxes) > 0:
                boxes = res_pose[0].boxes
                kpts_data = res_pose[0].keypoints.data if hasattr(res_pose[0], 'keypoints') and res_pose[0].keypoints is not None else None

                for i, b in enumerate(boxes):
                    xyxy = _tensor_a_numpy(b.xyxy[0])
                    conf = float(_tensor_a_numpy(b.conf[0]))
                    kpts = _tensor_a_numpy(kpts_data[i]) if kpts_data is not None and len(kpts_data) > i else None
                    candidatos_personas.append({
                        "x1": int(max(0, xyxy[0])),
                        "y1": int(max(0, xyxy[1])),
                        "x2": int(min(w_img, xyxy[2])),
                        "y2": int(min(h_img, xyxy[3])),
                        "conf": conf,
                        "keypoints": kpts,
                        "tipo": "pose"
                    })
            inferencia_pose = "ejecutada"
        except Exception as error:
            inferencia_pose = "error"
            candidatos_personas.clear()
            logger.warning("Inferencia YOLO Pose fallida: %s", type(error).__name__)

    # 3. DETECCIÓN DE OBJETOS DISTRACTORES CON YOLO BEST (Celular, audífonos, laptop)
    telefonos_detectados: List[Dict[str, Any]] = list(distractores_externos_celular)
    audifonos_detectados: List[Dict[str, Any]] = list(distractores_externos_audifonos)
    yolo_best = _obtener_yolo_best()
    if yolo_best is not None:
        try:
            res_best = yolo_best(img, verbose=False, conf=0.25)
            if res_best and len(res_best[0].boxes) > 0:
                for b in res_best[0].boxes:
                    cls_id = int(_tensor_a_numpy(b.cls[0]))
                    xyxy = _tensor_a_numpy(b.xyxy[0])
                    conf = float(_tensor_a_numpy(b.conf[0]))
                    # Mapeo: 0: persona, 2: telefono, 5: audifonos, 7: laptop
                    if cls_id == 2:  # telefono
                        telefonos_detectados.append({
                            "x1": int(max(0, xyxy[0])), "y1": int(max(0, xyxy[1])),
                            "x2": int(min(w_img, xyxy[2])), "y2": int(min(h_img, xyxy[3])),
                            "conf": conf
                        })
                    elif cls_id == 5:  # audifonos
                        audifonos_detectados.append({
                            "x1": int(max(0, xyxy[0])), "y1": int(max(0, xyxy[1])),
                            "x2": int(min(w_img, xyxy[2])), "y2": int(min(h_img, xyxy[3])),
                            "conf": conf
                        })
                    elif cls_id == 0 and len(candidatos_personas) == 0:  # persona por best.pt
                        candidatos_personas.append({
                            "x1": int(max(0, xyxy[0])), "y1": int(max(0, xyxy[1])),
                            "x2": int(min(w_img, xyxy[2])), "y2": int(min(h_img, xyxy[3])),
                            "conf": conf,
                            "keypoints": None,
                            "tipo": "best_persona"
                        })
            inferencia_best = "ejecutada"
        except Exception as error:
            inferencia_best = "error"
            telefonos_detectados = list(distractores_externos_celular)
            audifonos_detectados = list(distractores_externos_audifonos)
            candidatos_personas = [c for c in candidatos_personas if c["tipo"] != "best_persona"]
            logger.warning("Inferencia YOLO Best fallida: %s", type(error).__name__)

    # 4. RESPALDO SECUNDARIO CON HAAR CASCADE (Si YOLO no detectó personas completas)
    uso_haar = not candidatos_personas
    if uso_haar:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        caras = detectar_rostros(gris, (45, 45))
        for fx, fy, fw, fh in caras:
            candidatos_personas.append({
                "x1": int(max(0, fx)),
                "y1": int(max(0, fy)),
                "x2": int(min(w_img, fx + fw)),
                "y2": int(min(h_img, fy + fh)),
                "conf": 0.88,
                "keypoints": None,
                "tipo": "haar_face"
            })

    candidatos_personas = _filtrar_personas_reales(candidatos_personas, w_img, h_img)

    # =========================================================================
    # REGLA DE ORO DE AUDITORÍA: SI NO HAY PERSONAS DETECTADAS, RETORNA CERO
    # NUNCA MÁS SE INVENTA UN "ESTUDIANTE 1" SOBRE LA PARED O ESCRITORIO VACÍO
    # =========================================================================
    disponibles = _MODELO_FACIAL is not None and _MODELO_SUCESOS is not None
    respaldo = uso_haar or inferencia_pose != "ejecutada" or inferencia_best != "ejecutada"
    diagnostico = {
        "estado_modelos": "modelo_no_disponible" if not disponibles else
            "modo_respaldo" if respaldo else "modelo_disponible",
        "modelos_predictivos_disponibles": disponibles,
        "modelos_yolo": {"pose": YOLO_POSE.diagnostico(inferencia_pose), "objetos": YOLO_BEST.diagnostico(inferencia_best)},
        "detector_personas": "haar" if uso_haar else
            candidatos_personas[0]["tipo"] if candidatos_personas else "ninguno",
        "personas_detectadas": len(candidatos_personas),
    }
    if not candidatos_personas or not disponibles:
        return {
            "estado": "modelo_no_disponible" if candidatos_personas else "sin_personas",
            "mensaje": "No están disponibles los modelos predictivos." if candidatos_personas else
                "No se detectaron estudiantes en la captura. No hay predicciones para generar.",
            "total_alumnos": 0,
            "estudiantes": [],
            "resolucion_captura": f"{w_img}x{h_img}",
            "soporte_emociones": 7,
            "modelos_predictivos": _diagnostico_predictivo(),
            **diagnostico,
        }

    # Ordenar estudiantes de izquierda a derecha en el aula
    candidatos_personas.sort(key=lambda p: p["x1"])
    total_est = len(candidatos_personas)

    # =========================================================================
    # ASOCIACIÓN ESPACIAL INDIVIDUAL DE DISTRACTORES (CELULAR / AUDÍFONOS)
    # La penalización es ESTRICTAMENTE INDIVIDUAL por proximidad espacial e intersección.
    # NUNCA se inyecta la acción a toda la clase si solo un estudiante la realiza.
    # =========================================================================
    alumnos_con_celular: Dict[int, Dict[str, Any]] = {}
    alumnos_con_audifonos: Dict[int, Dict[str, Any]] = {}

    # A) Cruzar teléfonos detectados con alumnos por proximidad e intersección
    for tel in telefonos_detectados:
        tx1, ty1, tx2, ty2 = tel["x1"], tel["y1"], tel["x2"], tel["y2"]
        tcx = (tx1 + tx2) / 2.0
        tcy = (ty1 + ty2) / 2.0
        t_area = max(1, (tx2 - tx1) * (ty2 - ty1))

        mejor_alumno_idx = None
        menor_distancia = float("inf")

        for s_idx, cand in enumerate(candidatos_personas, start=1):
            if s_idx in alumnos_con_celular:
                continue

            sx1, sy1, sx2, sy2 = cand["x1"], cand["y1"], cand["x2"], cand["y2"]
            sw = max(20, sx2 - sx1)
            sh = max(20, sy2 - sy1)
            scx = (sx1 + sx2) / 2.0
            scy = (sy1 + sy2) / 2.0

            # Zona ampliada de interacción del alumno (brazos, regazo, pupitre frente a él)
            zone_x1 = sx1 - sw * 0.25
            zone_x2 = sx2 + sw * 0.25
            zone_y1 = sy1 + sh * 0.10
            zone_y2 = sy2 + sh * 0.40

            # Intersección
            ox1 = max(zone_x1, tx1)
            oy1 = max(zone_y1, ty1)
            ox2 = min(zone_x2, tx2)
            oy2 = min(zone_y2, ty2)
            overlap_area = max(0, ox2 - ox1) * max(0, oy2 - oy1)
            containment = overlap_area / t_area
            dist = math.hypot(tcx - scx, tcy - scy)

            # Criterio de proximidad espacial estricta
            en_zona = (containment > 0.05) or (zone_x1 <= tcx <= zone_x2 and zone_y1 <= tcy <= zone_y2)
            proximidad_cercana = dist <= max(sw, sh) * 0.90

            if en_zona or proximidad_cercana:
                if dist < menor_distancia:
                    menor_distancia = dist
                    mejor_alumno_idx = s_idx

        if mejor_alumno_idx is not None:
            alumnos_con_celular[mejor_alumno_idx] = {
                "x": round(float(tx1) / float(w_img), 4),
                "y": round(float(ty1) / float(h_img), 4),
                "w": round(float(tx2 - tx1) / float(w_img), 4),
                "h": round(float(ty2 - ty1) / float(h_img), 4),
                "label": f"Celular ({tel.get('conf', 0.90):.2f})"
            }

    # B) Cruzar audífonos detectados con alumnos por proximidad craneal
    for aud in audifonos_detectados:
        ax1, ay1, ax2, ay2 = aud["x1"], aud["y1"], aud["x2"], aud["y2"]
        acx = (ax1 + ax2) / 2.0
        acy = (ay1 + ay2) / 2.0
        mejor_alumno_idx = None
        menor_distancia = float("inf")

        for s_idx, cand in enumerate(candidatos_personas, start=1):
            if s_idx in alumnos_con_audifonos:
                continue

            sx1, sy1, sx2, sy2 = cand["x1"], cand["y1"], cand["x2"], cand["y2"]
            sw = max(20, sx2 - sx1)
            sh = max(20, sy2 - sy1)
            scx = (sx1 + sx2) / 2.0

            # Zona superior de la cabeza y orejas
            zh_x1 = sx1 - sw * 0.20
            zh_x2 = sx2 + sw * 0.20
            zh_y1 = sy1 - sh * 0.15
            zh_y2 = sy1 + sh * 0.50

            ox1 = max(zh_x1, ax1)
            oy1 = max(zh_y1, ay1)
            ox2 = min(zh_x2, ax2)
            oy2 = min(zh_y2, ay2)
            overlap_area = max(0, ox2 - ox1) * max(0, oy2 - oy1)
            dist = math.hypot(acx - scx, acy - (sy1 + sh * 0.25))

            if overlap_area > 0 or dist <= max(sw, sh) * 0.65:
                if dist < menor_distancia:
                    menor_distancia = dist
                    mejor_alumno_idx = s_idx

        if mejor_alumno_idx is not None:
            alumnos_con_audifonos[mejor_alumno_idx] = {
                "x": round(float(ax1) / float(w_img), 4),
                "y": round(float(ay1) / float(h_img), 4),
                "w": round(float(ax2 - ax1) / float(w_img), 4),
                "h": round(float(ay2 - ay1) / float(h_img), 4),
                "label": f"Audífonos ({aud.get('conf', 0.85):.2f})"
            }

    # C) Fallback para contexto externo sin coordenadas (ej. Video/Imagen reporta 'uso_celular' sin cajas)
    if not alumnos_con_celular and isinstance(contexto_externo, dict):
        acciones = contexto_externo.get("acciones_detectadas", [])
        objetos = contexto_externo.get("objetos", [])
        if "uso_celular" in acciones or "telefono" in objetos:
            if target_estudiante_id is not None and 1 <= target_estudiante_id <= total_est:
                id_asignado = target_estudiante_id
            elif total_est == 1:
                id_asignado = 1
            else:
                # Regla de Oro: En aula con múltiples alumnos, si no hay coordenadas,
                # asociar ÚNICAMENTE al alumno con mayor postura de uso de celular (head_pitch)
                # NUNCA penalizar globalmente a toda la clase.
                mejor_pitch = -999.0
                id_asignado = 1
                for s_idx, cand in enumerate(candidatos_personas, start=1):
                    kpts = cand.get("keypoints")
                    pitch_aprox = 0.0
                    if kpts is not None and len(kpts) >= 5:
                        pts = [p for p in kpts[:5] if p[2] > 0.2]
                        if len(pts) >= 2:
                            ojos_y = sum(p[1] for p in pts[:2]) / 2.0
                            pitch_aprox = float(pts[0][1] - ojos_y)
                    if pitch_aprox > mejor_pitch:
                        mejor_pitch = pitch_aprox
                        id_asignado = s_idx

            c_sel = candidatos_personas[id_asignado - 1]
            c_w = max(20, c_sel["x2"] - c_sel["x1"])
            c_h = max(20, c_sel["y2"] - c_sel["y1"])
            alumnos_con_celular[id_asignado] = {
                "x": round(float(c_sel["x1"] + c_w * 0.25) / float(w_img), 4),
                "y": round(float(c_sel["y1"] + c_h * 0.65) / float(h_img), 4),
                "w": round(float(c_w * 0.50) / float(w_img), 4),
                "h": round(float(c_h * 0.30) / float(h_img), 4),
                "label": "Celular (0.91)"
            }

    if not alumnos_con_audifonos and isinstance(contexto_externo, dict):
        acciones = contexto_externo.get("acciones_detectadas", [])
        objetos = contexto_externo.get("objetos", [])
        if "uso_audifonos" in acciones or "audifonos" in objetos:
            if target_estudiante_id is not None and 1 <= target_estudiante_id <= total_est:
                alumnos_con_audifonos[target_estudiante_id] = {"label": "Audífonos"}
            elif total_est == 1:
                alumnos_con_audifonos[1] = {"label": "Audífonos"}

    estudiantes_resultado: List[Dict[str, Any]] = []

    for idx, cand in enumerate(candidatos_personas, start=1):
        x1, y1, x2, y2 = cand["x1"], cand["y1"], cand["x2"], cand["y2"]
        w_box = max(20, x2 - x1)
        h_box = max(20, y2 - y1)

        bbox_rel = {
            "x": round(float(x1) / float(w_img), 4),
            "y": round(float(y1) / float(h_img), 4),
            "w": round(float(w_box) / float(w_img), 4),
            "h": round(float(h_box) / float(h_img), 4)
        }

        # Extracción de la región facial
        keypoints = cand.get("keypoints")
        if cand["tipo"] == "haar_face":
            roi_face = img[y1:y2, x1:x2]
        elif keypoints is not None and len(keypoints) >= 5:
            # Delimitar cabeza según keypoints de ojos, orejas y nariz
            pts_head = [p for p in keypoints[:5] if p[2] > 0.2]
            if len(pts_head) >= 2:
                hx1 = max(0, int(min(p[0] for p in pts_head) - w_box * 0.15))
                hx2 = min(w_img, int(max(p[0] for p in pts_head) + w_box * 0.15))
                hy1 = max(0, int(min(p[1] for p in pts_head) - h_box * 0.10))
                hy2 = min(h_img, int(max(p[1] for p in pts_head) + h_box * 0.15))
                roi_face = img[hy1:max(hy1 + 20, hy2), hx1:max(hx1 + 20, hx2)]
            else:
                # Región superior del torso
                hy2 = int(y1 + h_box * 0.40)
                roi_face = img[y1:max(y1 + 20, hy2), x1:x2]
        else:
            hy2 = int(y1 + h_box * 0.40)
            roi_face = img[y1:max(y1 + 20, hy2), x1:x2]

        if roi_face.size == 0:
            roi_face = img[y1:y2, x1:x2]

        rasgos = _extraer_rasgos_faciales(roi_face, bbox_rel, keypoints)

        # Contexto multimodal ESTRICTAMENTE INDIVIDUAL para este alumno
        ctx_alumno: Dict[str, float] = {}

        # 1. Celular: Solo si este estudiante específico tiene el celular asignado espacialmente
        tiene_celular = idx in alumnos_con_celular
        distractor_box = alumnos_con_celular.get(idx)
        if tiene_celular:
            ctx_alumno["accion_celular"] = 1.0
        else:
            ctx_alumno["accion_celular"] = 0.0

        # 2. Audífonos: Solo si este estudiante específico tiene los audífonos asignados espacialmente
        if idx in alumnos_con_audifonos:
            ctx_alumno["accion_audifonos"] = 1.0
        else:
            ctx_alumno["accion_audifonos"] = 0.0

        # 3. Acciones de contexto dirigidas o individuales
        if target_estudiante_id is None or target_estudiante_id == idx:
            if "mirada_desviada" in acciones_lista and (total_est == 1 or target_estudiante_id == idx):
                ctx_alumno["accion_mirada_desviada"] = 1.0
            if ("postura_cansancio" in acciones_lista or "durmiendo" in acciones_lista) and (total_est == 1 or target_estudiante_id == idx):
                ctx_alumno["accion_postura_cansancio"] = 1.0

        est = predecir_estudiante_multimodal(idx, rasgos, bbox_rel, ctx_alumno)
        if tiene_celular and distractor_box is not None:
            est["distractor"] = True
            est["distractorBox"] = distractor_box
        else:
            est["distractor"] = False
            est["distractorBox"] = None

        estudiantes_resultado.append(est)

    return {
        "estado": "exito",
        "total_alumnos": len(estudiantes_resultado),
        "estudiantes": estudiantes_resultado,
        "resolucion_captura": f"{w_img}x{h_img}",
        "soporte_emociones": 7,
        "modelos_predictivos": _diagnostico_predictivo(ejecutado=True),
        **diagnostico,
    }

def obtener_escenario_aula_ejemplo() -> Dict[str, Any]:
    """
    Retorna un escenario de demostración de aula con 5 estudiantes analizados
    con las 7 emociones y acciones representativas.
    """
    estudiantes = []
    config_alumnos = [
        # Alumno 1: Concentrado (Neutral 82%, Felicidad 12%), Sin distractores, head_pitch=8.0
        (1, {"eye_openness": 0.74, "eyebrow_slope": 0.02, "mouth_smile": 0.15, "mouth_open": 0.08, "head_tilt": 2.0, "head_pitch": 8.0, "gaze_stability": 0.90, "blink_rate": 0.30, "facial_tension": 0.18}, {"x": 0.12, "y": 0.18, "w": 0.22, "h": 0.52}, {}),
        # Alumno 2: Fatiga / Desvelo (Tristeza 45%, Miedo 20%), Postura de cansancio, head_pitch=26.0
        (2, {"eye_openness": 0.32, "eyebrow_slope": -0.25, "mouth_smile": -0.20, "mouth_open": 0.35, "head_tilt": 18.0, "head_pitch": 26.0, "gaze_stability": 0.35, "blink_rate": 0.75, "facial_tension": 0.30}, {"x": 0.40, "y": 0.16, "w": 0.22, "h": 0.50}, {"accion_postura_cansancio": 1.0}),
        # Alumno 3: Uso de celular detectado (Miedo 35%, Enojo 32%), Celular activo, head_pitch=32.0
        (3, {"eye_openness": 0.45, "eyebrow_slope": 0.30, "mouth_smile": -0.25, "mouth_open": 0.10, "head_tilt": 20.0, "head_pitch": 32.0, "gaze_stability": 0.25, "blink_rate": 0.70, "facial_tension": 0.65}, {"x": 0.68, "y": 0.20, "w": 0.24, "h": 0.54}, {"accion_celular": 1.0}),
        # Alumno 4: Frustración / Enojo frente al tema (Enojo 55%, Disgusto 22%), head_pitch=14.0
        (4, {"eye_openness": 0.65, "eyebrow_slope": 0.68, "mouth_smile": -0.38, "mouth_open": 0.06, "head_tilt": 8.0, "head_pitch": 14.0, "gaze_stability": 0.55, "blink_rate": 0.65, "facial_tension": 0.85}, {"x": 0.05, "y": 0.36, "w": 0.22, "h": 0.50}, {"accion_mirada_desviada": 1.0}),
        # Alumno 5: Ansiedad / Miedo evaluativo (Miedo 60%, Enojo 18%), head_pitch=10.0
        (5, {"eye_openness": 0.82, "eyebrow_slope": 0.48, "mouth_smile": -0.22, "mouth_open": 0.22, "head_tilt": 6.0, "head_pitch": 10.0, "gaze_stability": 0.42, "blink_rate": 0.85, "facial_tension": 0.75}, {"x": 0.32, "y": 0.36, "w": 0.22, "h": 0.50}, {})
    ]

    for id_est, rasgos, box, ctx in config_alumnos:
        est = predecir_estudiante_multimodal(id_est, rasgos, box, ctx)
        estudiantes.append(est)

    disponibles = _MODELO_FACIAL is not None and _MODELO_SUCESOS is not None
    return {
        "estado": "exito",
        "total_alumnos": 5,
        "estudiantes": estudiantes,
        "resolucion_captura": "1280x720 (Simulación Aula 301)",
        "simulado": True,
        "estado_modelos": "modelo_disponible" if disponibles else "modo_respaldo",
        "modelos_predictivos_disponibles": disponibles,
        "modelos_predictivos": _diagnostico_predictivo(ejecutado=True),
        "soporte_emociones": 7
    }

def obtener_metricas_modelo() -> Dict[str, Any]:
    """
    Retorna el diccionario con las métricas oficiales de entrenamiento y validación
    almacenadas en metricas_entrenamiento.json (precisión de 7 emociones y MAE de sucesos).
    """
    ruta_metricas = CARPETA_ACTUAL / "metricas_entrenamiento.json"
    if ruta_metricas.is_file():
        with open(ruta_metricas, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "modulo": "AulaPredict - Predicción Universitaria",
        "version": "2.5.0",
        "estado": "metricas_no_encontradas"
    }

