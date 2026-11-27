"""Une segmentación, clasificación profesor/estudiante, reconocimiento de
voz, fusión de canales y decisión en un solo paso por ventana de audio.
Esta es la pieza que tanto el simulador (Fase 2) como el servidor en vivo
(Fase 4) deben llamar.

Las piezas de la Fase 5 (reconocer el apellido del profesor, verificar que
la respuesta sea válida) son opcionales: si no se pasa un `reconocedor_voz`,
la función se comporta exactamente como en la Fase 2 (sin texto, solo
identificación de hablante).

La publicación al bus de eventos (Fase 6, sección 9 de
contexto_sistema_asistencia.md) también es opcional y no depende de cómo se
transporta: este módulo no sabe nada de WebSockets ni de FastAPI, solo le
entrega al llamador (`servidor/app.py`, o un simulador) un diccionario con la
forma exacta del contrato, a través de `publicar_evento`."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import pandas as pd
import numpy as np

from .estado_asistencia import EstadoAsistencia, EventoAsistencia
from .fusion import agrupar_por_solapamiento, calidad_relativa, elegir_canales, fusionar_embeddings
from .nombre_profesor import resolver_candidatos_por_apellido
from .reconocimiento_voz import ReconocedorVoz, es_respuesta_valida
from .segmentacion import SegmentoDetectado, segmentar_canal

from asistencia.motor import MotorDecision  # noqa: E402  (requiere el sys.path de __init__.py)

RESPUESTAS_VALIDAS_POR_DEFECTO = ["presente", "aqui", "aca", "si"]

_CONTADOR_DEPURACION = 0


def _guardar_audio_depuracion(carpeta: Path, etiqueta: str, canal: str, audio: np.ndarray, frecuencia_hz: int) -> None:
    """Guarda el segmento tal cual se lo manda a Whisper, para poder
    escucharlo y saber si el sistema está evaluando habla real o ruido.
    Solo se usa si se pasa `carpeta_depuracion` a `procesar_ventana` — no es
    parte del comportamiento normal."""
    global _CONTADOR_DEPURACION
    import soundfile as sf

    carpeta.mkdir(parents=True, exist_ok=True)
    _CONTADOR_DEPURACION += 1
    nombre_canal_seguro = "".join(c if c.isalnum() else "_" for c in canal)
    ruta = carpeta / f"{_CONTADOR_DEPURACION:04d}_{etiqueta}_{nombre_canal_seguro}.wav"
    sf.write(str(ruta), audio, frecuencia_hz)


def _evento_llamado(candidatos: list[str], confianza: float, momento_ms: int) -> dict:
    """`estudiante` va vacío cuando el llamado tiene varios candidatos
    (apellido repetido): el contrato de la sección 9 lo pensó para un solo
    estudiante, así que se agrega `candidatos` como extensión — acordada con
    el grupo de video cuando se coordine (sección 14, pregunta pendiente)."""
    return {
        "tipo": "audio.llamado",
        "fuente": "audio",
        "t": momento_ms,
        "estudiante": candidatos[0] if len(candidatos) == 1 else None,
        "candidatos": candidatos,
        "confianza": round(confianza, 3),
    }


def _evento_asistencia(evento: EventoAsistencia, momento_ms: int) -> dict:
    return {
        "tipo": "audio.asistencia",
        "fuente": "audio",
        "t": momento_ms,
        "estudiante": evento.estudiante,
        "decision": evento.decision,
        "confianza": round(evento.confianza, 3),
        "canales": evento.canales,
    }


def _es_segmento_profesor(segmento: SegmentoDetectado, canal_profesor: str) -> bool:
    """Heurística mientras no haya voz del profesor inscrita (sección 13 de
    contexto_sistema_asistencia.md): se trata como profesor lo que llega
    por el canal más cercano a él."""
    return segmento.canal == canal_profesor


def procesar_ventana(
    canales_audio: dict[str, np.ndarray],
    frecuencia_hz: int,
    motor: MotorDecision,
    estado: EstadoAsistencia,
    desplazamiento_s: float = 0.0,
    umbral_silencio_db: float = 35.0,
    reconocedor_voz: ReconocedorVoz | None = None,
    estudiantes: pd.DataFrame | None = None,
    canal_profesor: str = "laptop",
    umbral_apellido: float = 80.0,
    respuestas_validas: list[str] | None = None,
    exigir_respuesta_valida: bool = True,
    publicar_evento: Callable[[dict], None] | None = None,
    carpeta_depuracion: Path | None = None,
    obtener_momento_actual: Callable[[], float] | None = None,
) -> list[EventoAsistencia]:
    """Procesa un bloque de audio (uno por canal) y actualiza el estado de
    la asistencia. `desplazamiento_s` ubica este bloque en la línea de
    tiempo global de la sesión — sirve para agrupar segmentos entre sí
    dentro de este bloque, pero es un valor calculado ANTES de transcribir
    nada, así que si el reconocimiento de voz tarda varios segundos (Whisper
    en CPU, con varios intentos en el mismo bloque) ya queda desactualizado
    para cuando se fija o se revisa un llamado — un llamado podía nacer
    "vencido" porque el reloj usado era el de antes de empezar a procesar,
    no el de ahora. `obtener_momento_actual`, si se pasa, se usa en su lugar
    para el momento exacto del llamado y de cada decisión (reloj real al
    momento de decidir, no al momento de empezar el bloque); si no se pasa,
    se usa el valor calculado a partir de `desplazamiento_s` como antes
    (lo que necesita el simulador, que no tiene un reloj de verdad).

    `publicar_evento`, si se pasa, se llama con cada evento ya armado según
    el contrato del bus (sección 9): una vez por llamado fijado por voz
    (`audio.llamado`) y una vez por cada decisión de asistencia
    (`audio.asistencia`). No se llama en el modo manual (`POST /api/llamado`),
    que no pasa por aquí — ese caso lo publica directamente `servidor/app.py`."""
    segmentos: list[SegmentoDetectado] = []
    for canal, audio in canales_audio.items():
        for segmento in segmentar_canal(canal, audio, frecuencia_hz, umbral_silencio_db):
            segmentos.append(
                SegmentoDetectado(canal, segmento.inicio_s + desplazamiento_s, segmento.fin_s + desplazamiento_s, segmento.audio)
            )

    if not segmentos:
        return []
    print(f"[segmentacion] {len(segmentos)} segmento(s): {[(s.canal, round(s.fin_s - s.inicio_s, 2)) for s in segmentos]}")

    usar_reconocimiento_voz = reconocedor_voz is not None and estudiantes is not None
    eventos = []

    # El canal del profesor se separa ANTES de agrupar por solapamiento, y
    # se agrupa y procesa aparte. Antes, un solo segmento del profesor (o
    # ruido tomado por él, que con un micrófono siempre encendido es
    # frecuente) quedaba en el mismo grupo que lo que pasaba al mismo
    # tiempo en los demás canales, y como el profesor "gana" (se descarta
    # el resto del grupo), las respuestas reales de los estudiantes nunca
    # llegaban a evaluarse. El canal del profesor y los celulares de los
    # estudiantes son fuentes de audio independientes — no tiene sentido
    # fusionarlos como si fueran varios micrófonos captando lo mismo.
    if usar_reconocimiento_voz:
        segmentos_profesor_todos = [s for s in segmentos if _es_segmento_profesor(s, canal_profesor)]
        segmentos_resto = [s for s in segmentos if not _es_segmento_profesor(s, canal_profesor)]
    else:
        segmentos_profesor_todos = []
        segmentos_resto = segmentos

    for grupo_profesor in agrupar_por_solapamiento(segmentos_profesor_todos):
        segmento_profesor = max(grupo_profesor, key=lambda s: calidad_relativa(s.audio))
        texto = reconocedor_voz.transcribir(segmento_profesor.audio, frecuencia_hz)
        candidatos, puntaje, entendido = resolver_candidatos_por_apellido(texto, estudiantes, umbral_apellido)
        momento_llamado = obtener_momento_actual() if obtener_momento_actual is not None else min(s.inicio_s for s in grupo_profesor)
        if entendido:
            estado.fijar_llamado(candidatos, momento_llamado)
            if publicar_evento is not None:
                publicar_evento(_evento_llamado(candidatos, puntaje / 100.0, int(time.time() * 1000)))
        else:
            estado.marcar_llamado_no_entendido()
        print(f"[voz profesor] canal={segmento_profesor.canal!r} texto={texto!r} entendido={entendido}")
        if carpeta_depuracion is not None:
            _guardar_audio_depuracion(carpeta_depuracion, "profesor", segmento_profesor.canal, segmento_profesor.audio, frecuencia_hz)

    for grupo in agrupar_por_solapamiento(segmentos_resto):
        elegidos = elegir_canales(grupo)

        if usar_reconocimiento_voz:
            mejor_canal = max(elegidos, key=lambda s: calidad_relativa(s.audio))
            texto_respuesta = reconocedor_voz.transcribir(mejor_canal.audio, frecuencia_hz)
            valida = es_respuesta_valida(texto_respuesta, respuestas_validas or RESPUESTAS_VALIDAS_POR_DEFECTO)
            print(f"[voz estudiante] canal={mejor_canal.canal!r} texto={texto_respuesta!r} valida={valida}")
            if carpeta_depuracion is not None:
                _guardar_audio_depuracion(carpeta_depuracion, "estudiante", mejor_canal.canal, mejor_canal.audio, frecuencia_hz)
            if exigir_respuesta_valida and not valida:
                continue  # descarta risas, conversaciones y ruido
            # Ya se confirmó que ESTE canal dijo la respuesta de verdad (con
            # Whisper); la huella de voz se saca solo de él. Fusionar con
            # otros canales del grupo (pensado para varios celulares
            # captando al MISMO estudiante) es arriesgado aquí: un canal que
            # solo coincidió en el tiempo pero nunca se confirmó que tuviera
            # la misma respuesta (ej. el micrófono de la laptop con ruido de
            # fondo) puede diluir la huella real — confirmado en una prueba
            # real (evento con canales ["laptop", "Walter"] y confianza muy
            # baja por el ruido mezclado).
            elegidos = [mejor_canal]

        vectores_con_calidad = [
            (motor.extraer_embedding(s.audio, frecuencia_hz), calidad_relativa(s.audio)) for s in elegidos
        ]
        vector_fundido = fusionar_embeddings(vectores_con_calidad)

        momento_evento = obtener_momento_actual() if obtener_momento_actual is not None else min(s.inicio_s for s in grupo)
        candidatos = estado.llamado_vigente_carpeta(momento_evento)
        resultado = motor.decidir_vector(vector_fundido, candidatos)
        print(
            f"[identificacion] canal={elegidos[0].canal!r} decision={resultado['decision']!r} "
            f"confianza={resultado['confianza']:.3f} similitud={resultado['similitud']:.3f} "
            f"mejores={[(c, round(p, 3)) for c, p in resultado['mejores_opciones']]}"
        )

        evento = estado.registrar_evento(momento_evento, resultado, canales=[s.canal for s in elegidos])
        eventos.append(evento)
        if publicar_evento is not None:
            publicar_evento(_evento_asistencia(evento, int(time.time() * 1000)))
    return eventos
