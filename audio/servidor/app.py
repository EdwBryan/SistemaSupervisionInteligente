"""Servidor de audio en vivo (Fase 4). Recibe audio de los celulares por
WebSocket y del micrófono de la laptop, los procesa en ventanas cortas con
el motor de decisión de la Fase 1 y la fusión de canales de la Fase 2, y
sirve el panel web del profesor (Fase 3, sección 8.5) con su propio
WebSocket de estado en vivo."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RAIZ_MODELO = RAIZ_PROYECTO / "modelo_asistencia"
for ruta in (RAIZ_MODELO, RAIZ_PROYECTO):
    if str(ruta) not in sys.path:
        sys.path.insert(0, str(ruta))

from asistencia.datos import construir_mapa_oficial_a_carpeta  # noqa: E402
from asistencia.motor import MotorDecision  # noqa: E402
from servidor.asistencia_db import guardar_sesion  # noqa: E402
from servidor.bus_eventos.bus import BusEventos, construir_evento  # noqa: E402
from servidor.config import cargar_config_servidor, resolver_perfil_activo  # noqa: E402
from servidor.entrada_audio.gestor_canales import GestorCanales  # noqa: E402
from servidor.entrada_audio.microfono_laptop import CapturaMicrofonoLaptop, dispositivo_entrada_disponible  # noqa: E402
from servidor.grabacion_sesion import GrabadorSesion  # noqa: E402
from servidor.procesamiento.estado_asistencia import EstadoAsistencia  # noqa: E402
from servidor.procesamiento.procesar import procesar_ventana  # noqa: E402
from servidor.procesamiento.reconocimiento_voz import ReconocedorVoz  # noqa: E402

try:
    # line_buffering=True: al redirigir la salida a un archivo de log, Python
    # la deja con buffer completo por defecto y los print() del bucle en vivo
    # tardan en aparecer (o nunca, si el proceso se mata antes de llenarlo).
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except AttributeError:
    pass


class _ConsolaConArchivo:
    """Todo lo que se imprime (segmentación, identificación, errores) queda
    también guardado en un archivo, además de mostrarse en la consola — las
    líneas de depuración de una prueba en vivo se pierden rápido con el
    scroll de la terminal y no hay forma de recuperarlas después."""

    def __init__(self, consola, archivo):
        self._consola = consola
        self._archivo = archivo

    def write(self, texto: str) -> int:
        self._archivo.write(texto)
        self._archivo.flush()
        return self._consola.write(texto)

    def flush(self) -> None:
        self._archivo.flush()
        self._consola.flush()


CARPETA_LOGS = Path(__file__).resolve().parent / "logs"
CARPETA_LOGS.mkdir(parents=True, exist_ok=True)
_ruta_log = CARPETA_LOGS / f"servidor_{time.strftime('%Y%m%d_%H%M%S')}.log"
_archivo_log = open(_ruta_log, "a", encoding="utf-8")
sys.stdout = _ConsolaConArchivo(sys.stdout, _archivo_log)
sys.stderr = _ConsolaConArchivo(sys.stderr, _archivo_log)
print(f"Guardando una copia de todo lo que se imprime en: {_ruta_log}")

FRECUENCIA_HZ = 16000
VENTANA_PROCESAMIENTO_S = 1.5
CLIENTE_CELULAR_DIR = RAIZ_PROYECTO / "cliente_celular"
PANEL_DIR = RAIZ_PROYECTO / "panel"
NOMBRE_CURSO = "Percepción Computacional"  # un solo curso en todo el proyecto; no hay selector real que elegir
USAR_MICROFONO_LAPTOP = os.environ.get("USAR_MICROFONO_LAPTOP", "1") != "0"
GRABAR_SESION = os.environ.get("GRABAR_SESION", "0") == "1"
CARPETA_GRABACIONES_SESION = Path(__file__).resolve().parent / "grabaciones_sesion"
# Guarda cada segmento que se manda a Whisper como un .wav, para poder
# escucharlo y saber si el sistema está evaluando habla real o ruido
# (depuración de la Fase 4/5 en condiciones reales). Activado por defecto
# mientras se depura con pruebas reales; poner DEPURAR_AUDIO=0 para apagarlo.
DEPURAR_AUDIO = os.environ.get("DEPURAR_AUDIO", "1") == "1"
CARPETA_DEPURACION_AUDIO = Path(__file__).resolve().parent / "depuracion_audio"

app = FastAPI(title="Servidor de asistencia por voz - entrada en vivo")

config_servidor = cargar_config_servidor()

gestor_canales = GestorCanales()
bus = BusEventos()
panel_canal = BusEventos()  # mismo relevo, pero el panel solo recibe: no manda nada por aquí
motor: MotorDecision | None = None
estado: EstadoAsistencia | None = None
captura_laptop: CapturaMicrofonoLaptop | None = None
reconocedor_voz: ReconocedorVoz | None = None
estudiantes_df: pd.DataFrame | None = None
momento_inicio: float = 0.0
sesion_activa = False
metricas_retraso: list[float] = []
ultimos_eventos: list[dict] = []
grabador: GrabadorSesion | None = None


def _ip_de(request: Request) -> str:
    return request.client.host if request.client else "desconocido"


async def exigir_pin(x_pin: str | None = Header(default=None)) -> None:
    pin_esperado = os.environ.get("REGISTRO_PIN_VIVO", "")
    if not pin_esperado or x_pin != pin_esperado:
        raise HTTPException(status_code=401, detail="PIN incorrecto")


def _pin_valido(pin: str | None) -> bool:
    pin_esperado = os.environ.get("REGISTRO_PIN_VIVO", "")
    return bool(pin_esperado) and pin == pin_esperado


def construir_estado_panel() -> dict:
    """El diccionario que recibe el panel por `/ws/panel`: la misma lista
    de `estado.resumen()`, pero con el nombre de cada estudiante (el panel
    no conoce `estudiantes.csv`) y el llamado actual ya traducido."""
    resumen = estado.resumen() if estado is not None else {"estado_por_estudiante": {}, "hora_marca": {}, "conteo": {}}
    nombres_por_id: dict[str, str] = {}
    apellidos_por_id: dict[str, str] = {}
    if estudiantes_df is not None:
        for _, fila in estudiantes_df.iterrows():
            nombres_por_id[fila["id"]] = f"{fila.get('apellidos', '')}, {fila.get('nombres', '')}".strip(", ")
            apellidos_por_id[fila["id"]] = str(fila.get("apellidos", ""))

    estudiantes_lista = [
        {
            "id": id_,
            "nombre": nombres_por_id.get(id_, id_),
            "estado": estado_valor,
            "hora_marca_s": resumen["hora_marca"].get(id_),
        }
        for id_, estado_valor in resumen["estado_por_estudiante"].items()
    ]
    # Ordenado por apellido (como pasaría lista un profesor real), no por
    # nombre de pila.
    estudiantes_lista.sort(key=lambda e: apellidos_por_id.get(e["id"], e["nombre"]))

    llamado_ids = estado.llamado_vigente_oficial(time.time() - momento_inicio) if estado is not None and sesion_activa else None
    return {
        "curso": NOMBRE_CURSO,
        "sesion_activa": sesion_activa,
        "estudiantes": estudiantes_lista,
        "conteo": resumen.get("conteo", {}),
        "llamado_actual": [nombres_por_id.get(i, i) for i in (llamado_ids or [])],
        "canales": gestor_canales.estado_canales(),
    }


async def difundir_estado_panel() -> None:
    await panel_canal.publicar(construir_estado_panel())


@app.on_event("startup")
async def iniciar() -> None:
    global motor, estado, captura_laptop, momento_inicio, reconocedor_voz, estudiantes_df
    motor = MotorDecision.cargar(str(RAIZ_MODELO / "config.yaml"))

    # Ajuste de los umbrales calibrados en la Fase 1 (sobre audio limpio de
    # enrolamiento) sin tocar modelo.joblib — en una prueba real con
    # celulares a distancia normal (no pegados a la boca, sección 3: "unos
    # 6 celulares repartidos por un salón de 40") la confianza baja mucho
    # respecto al audio de enrolamiento (confirmado: ~0.77 en limpio contra
    # 0.11-0.23 en vivo). Bajar esto aumenta el riesgo de identificar mal a
    # alguien (el modelo se calibró para <1% de falsos aceptados con el
    # umbral original) — es una decisión consciente, no el valor por
    # defecto del modelo.
    ajustes_umbrales = config_servidor.get("umbrales_decision", {})
    if ajustes_umbrales:
        for campo in ("umbral_alto", "umbral_bajo", "umbral_similitud", "margen_candidatos"):
            if campo in ajustes_umbrales:
                valor_anterior = getattr(motor.modelo, campo)
                setattr(motor.modelo, campo, float(ajustes_umbrales[campo]))
                print(f"Umbral ajustado desde config.yaml: {campo} {valor_anterior:.3f} -> {ajustes_umbrales[campo]}")

    ruta_estudiantes = RAIZ_MODELO / "datos" / "estudiantes.csv"
    estudiantes_df = (
        pd.read_csv(ruta_estudiantes, encoding="utf-8-sig") if ruta_estudiantes.exists() else pd.DataFrame(columns=["id"])
    )
    # Importante: se compara contra las clases que el modelo realmente conoce
    # (motor.estudiantes_inscritos), no contra todas las carpetas en disco —
    # una carpeta vacía (alguien que aceptó el consentimiento pero nunca
    # grabó nada) no debe contar como inscrito.
    mapa = construir_mapa_oficial_a_carpeta(estudiantes_df, motor.estudiantes_inscritos)
    ventana_llamado_s = config_servidor.get("asistencia", {}).get("ventana_llamado_s", 8.0)
    estado = EstadoAsistencia(estudiantes_df["id"].tolist(), mapa, ventana_llamado_s=ventana_llamado_s)

    perfil = resolver_perfil_activo(config_servidor)
    idioma = config_servidor.get("reconocimiento_nombre", {}).get("idioma", "es")
    try:
        reconocedor_voz = ReconocedorVoz(perfil["dispositivo"], perfil["modelo_whisper"], perfil["computo_whisper"], idioma)
        print(f"Reconocimiento de voz (apellido del profesor) activo: perfil '{perfil['nombre']}'.")
    except Exception as error:
        reconocedor_voz = None
        print(
            f"Aviso: no se pudo cargar el reconocimiento de voz ({error}). "
            "El llamado solo podrá fijarse a mano con POST /api/llamado (modo de respaldo)."
        )

    if USAR_MICROFONO_LAPTOP:
        if dispositivo_entrada_disponible():
            captura_laptop = CapturaMicrofonoLaptop(gestor_canales)
            captura_laptop.iniciar()
            print(f"Micrófono de la laptop activo como canal 'laptop' ({captura_laptop.frecuencia_hz} Hz).")
        else:
            print("Aviso: no se encontró un micrófono en esta computadora; el canal 'laptop' queda desactivado.")

    momento_inicio = time.time()
    asyncio.create_task(bucle_procesamiento())


@app.on_event("shutdown")
async def detener() -> None:
    if captura_laptop is not None:
        captura_laptop.detener()


@app.get("/microfono")
async def pagina_microfono() -> FileResponse:
    return FileResponse(CLIENTE_CELULAR_DIR / "index.html")


app.mount("/cliente_celular", StaticFiles(directory=str(CLIENTE_CELULAR_DIR)), name="cliente_celular")


@app.get("/panel")
async def pagina_panel() -> FileResponse:
    return FileResponse(PANEL_DIR / "index.html")


app.mount("/panel_estaticos", StaticFiles(directory=str(PANEL_DIR)), name="panel")


@app.websocket("/ws/microfono")
async def ws_microfono(websocket: WebSocket) -> None:
    await websocket.accept()
    canal = None
    try:
        datos_iniciales = await websocket.receive_json()
        if not _pin_valido(datos_iniciales.get("pin")):
            await websocket.close(code=4001, reason="PIN incorrecto")
            return
        nombre_canal = str(datos_iniciales.get("canal", "")).strip() or f"celular_{id(websocket)}"
        frecuencia_origen = int(datos_iniciales.get("frecuencia_hz", FRECUENCIA_HZ))
        canal = gestor_canales.registrar(nombre_canal, frecuencia_origen)
        await websocket.send_json({"ok": True, "canal": nombre_canal})

        while True:
            mensaje = await websocket.receive_bytes()
            bloque = np.frombuffer(mensaje, dtype=np.float32)
            canal.agregar(bloque)
    except WebSocketDisconnect:
        pass
    finally:
        if canal is not None:
            gestor_canales.quitar(canal.nombre)


@app.websocket("/bus")
async def ws_bus(websocket: WebSocket) -> None:
    """Bus local de eventos (sección 9): se conecta aquí el grupo de video
    (y cualquier otro módulo, como el futuro panel) para publicar y recibir
    eventos JSON. Lo que manda un cliente se reenvía a los demás; el módulo
    de audio publica los suyos directamente desde este proceso, sin pasar
    por un cliente WebSocket propio (ver `bucle_procesamiento` y
    `fijar_llamado`)."""
    if not _pin_valido(websocket.query_params.get("pin")):
        await websocket.close(code=4001, reason="PIN incorrecto")
        return
    await bus.conectar(websocket)
    try:
        while True:
            mensaje = await websocket.receive_json()
            await bus.publicar(mensaje, excluir=websocket)
    except WebSocketDisconnect:
        pass
    finally:
        bus.desconectar(websocket)


@app.websocket("/ws/panel")
async def ws_panel(websocket: WebSocket) -> None:
    """Panel web del profesor (sección 8.5): empuja el estado por
    WebSocket cada vez que cambia. Las acciones (iniciar/terminar sesión,
    fijar llamado a mano, confirmar una marca) se hacen por la API REST de
    abajo, no por aquí — este socket solo empuja, no recibe órdenes."""
    if not _pin_valido(websocket.query_params.get("pin")):
        await websocket.close(code=4001, reason="PIN incorrecto")
        return
    await panel_canal.conectar(websocket)
    try:
        await websocket.send_json(construir_estado_panel())
        while True:
            await websocket.receive_text()  # no se espera nada; solo detecta la desconexión
    except WebSocketDisconnect:
        pass
    finally:
        panel_canal.desconectar(websocket)


async def bucle_procesamiento() -> None:
    """Cada VENTANA_PROCESAMIENTO_S segundos, recoge lo acumulado de cada
    canal y lo procesa: segmentación, clasificación profesor/estudiante y
    reconocimiento de voz (Fase 5), fusión y decisión (Fases 1-2)."""
    nombre_canal_profesor = config_servidor.get("reconocimiento_nombre", {}).get("canal_profesor", "laptop")
    umbral_apellido = config_servidor.get("reconocimiento_nombre", {}).get("umbral_apellido", 80.0)
    respuestas_validas = config_servidor.get("respuestas_validas")
    exigir_respuesta_valida = config_servidor.get("exigir_respuesta_valida", True)
    umbral_silencio_db = config_servidor.get("segmentacion", {}).get("umbral_silencio_db", 35.0)

    while True:
        await asyncio.sleep(VENTANA_PROCESAMIENTO_S)
        try:
            # Siempre, aunque la sesión no esté activa: así el panel ve el
            # estado de los micrófonos desde antes de iniciar la asistencia.
            await difundir_estado_panel()
            if estado is None or motor is None or not sesion_activa:
                continue
            canales_audio = gestor_canales.extraer_todo_pendiente(FRECUENCIA_HZ)
            if not canales_audio:
                continue

            if grabador is not None:
                for nombre_canal, bloque in canales_audio.items():
                    grabador.agregar_audio(nombre_canal, bloque)

            inicio_proceso = time.time()
            desplazamiento_s = inicio_proceso - momento_inicio - VENTANA_PROCESAMIENTO_S

            # procesar_ventana puede tardar varios segundos (Whisper en CPU,
            # sobre todo con varios canales reales a la vez): se corre en un
            # hilo aparte con asyncio.to_thread para no congelar el resto del
            # servidor (el panel y los celulares dejaban de responder
            # mientras tanto — eso se sentía como que "la página se cae").
            # Dentro de ese hilo no hay bucle de eventos propio, así que el
            # callback solo junta los eventos; se publican al bus ya de
            # vuelta en el hilo principal, abajo.
            eventos_bus_pendientes: list[dict] = []
            eventos = await asyncio.to_thread(
                procesar_ventana,
                canales_audio,
                FRECUENCIA_HZ,
                motor,
                estado,
                desplazamiento_s=max(0.0, desplazamiento_s),
                umbral_silencio_db=umbral_silencio_db,
                reconocedor_voz=reconocedor_voz,
                estudiantes=estudiantes_df,
                canal_profesor=nombre_canal_profesor,
                umbral_apellido=umbral_apellido,
                respuestas_validas=respuestas_validas,
                exigir_respuesta_valida=exigir_respuesta_valida,
                publicar_evento=eventos_bus_pendientes.append,
                carpeta_depuracion=CARPETA_DEPURACION_AUDIO if DEPURAR_AUDIO else None,
                obtener_momento_actual=lambda: time.time() - momento_inicio,
            )
            for evento_bus in eventos_bus_pendientes:
                await bus.publicar(evento_bus)
                if grabador is not None:
                    grabador.registrar_evento(evento_bus)
            for evento in eventos:
                retraso = time.time() - inicio_proceso
                metricas_retraso.append(retraso)
                ultimos_eventos.append(
                    {
                        "momento_s": evento.momento_s,
                        "estudiante": evento.estudiante,
                        "decision": evento.decision,
                        "confianza": evento.confianza,
                        "similitud": evento.similitud,
                        "canales": evento.canales,
                        "retraso_s": round(retraso, 3),
                    }
                )
            if eventos:
                # Vuelve a empujar el estado ya actualizado, sin esperar al
                # siguiente ciclo — así una marca nueva se ve de inmediato.
                await difundir_estado_panel()
        except Exception as error:  # el bucle nunca debe morir en silencio
            import traceback

            print(f"Error en el bucle de procesamiento: {error}")
            traceback.print_exc()


class LlamadoPeticion(BaseModel):
    candidatos: list[str]


@app.post("/api/sesion/iniciar")
async def iniciar_sesion(_: None = Depends(exigir_pin)) -> dict:
    global sesion_activa, momento_inicio, grabador
    sesion_activa = True
    momento_inicio = time.time()
    if GRABAR_SESION:
        # Modo de grabación de sesión (sección 12): solo para la prueba
        # final en el aula (Fase 7), con aviso al grupo. Desactivado por
        # defecto — no se activa solo por correr el servidor.
        grabador = GrabadorSesion(CARPETA_GRABACIONES_SESION, FRECUENCIA_HZ)
        print(f"Grabación de sesión activa: guardando en {grabador.carpeta}")
    await difundir_estado_panel()
    return {"ok": True, "grabando": GRABAR_SESION}


@app.post("/api/sesion/terminar")
async def terminar_sesion(_: None = Depends(exigir_pin)) -> dict:
    global sesion_activa, grabador
    sesion_activa = False
    ruta_csv = None
    if estado is not None:
        estado.cerrar_sesion()
        resumen = estado.resumen()
        # Sección 8.5: la sesión se guarda en SQLite y, al cerrar, como CSV.
        ruta_csv = guardar_sesion(momento_inicio, time.time(), resumen["estado_por_estudiante"], resumen["hora_marca"], estudiantes_df)
    if grabador is not None:
        grabador.cerrar()
        print(f"Grabación de sesión guardada en {grabador.carpeta}")
        grabador = None
    await difundir_estado_panel()
    return {"ok": True, "resumen": estado.resumen() if estado else {}, "csv": str(ruta_csv) if ruta_csv else None}


@app.post("/api/sesion/reiniciar")
async def reiniciar_sesion(_: None = Depends(exigir_pin)) -> dict:
    """Vuelve a todos a 'pendiente' y borra los eventos, sin guardar nada.
    Para practicar antes de la toma real (agregado por la pagina integrada)."""
    global estado, sesion_activa, momento_inicio
    if estado is None:
        raise HTTPException(503, "El servidor todavía no terminó de iniciar.")
    estado = EstadoAsistencia(
        estado.estudiantes_del_curso, estado.mapa_oficial_a_carpeta, ventana_llamado_s=estado.ventana_llamado_s
    )
    ultimos_eventos.clear()
    sesion_activa = False
    momento_inicio = time.time()
    await difundir_estado_panel()
    return {"ok": True}


@app.post("/api/llamado")
async def fijar_llamado(datos: LlamadoPeticion, _: None = Depends(exigir_pin)) -> dict:
    if estado is None:
        raise HTTPException(503, "El servidor todavía no terminó de iniciar.")
    estado.fijar_llamado(datos.candidatos, time.time() - momento_inicio)
    evento_bus = construir_evento(
        "audio.llamado",
        "audio",
        estudiante=datos.candidatos[0] if len(datos.candidatos) == 1 else None,
        candidatos=datos.candidatos,
        confianza=1.0,  # llamado fijado a mano por el profesor, no por voz
    )
    await bus.publicar(evento_bus)
    if grabador is not None:
        grabador.registrar_evento(evento_bus)
    await difundir_estado_panel()
    return {"ok": True}


@app.post("/api/llamado/no_entendido")
async def llamado_no_entendido(_: None = Depends(exigir_pin)) -> dict:
    if estado is None:
        raise HTTPException(503, "El servidor todavía no terminó de iniciar.")
    estado.marcar_llamado_no_entendido()
    await difundir_estado_panel()
    return {"ok": True}


class ConfirmarPeticion(BaseModel):
    estudiante: str
    presente: bool = True


@app.post("/api/confirmar")
async def confirmar_manual(datos: ConfirmarPeticion, _: None = Depends(exigir_pin)) -> dict:
    """Confirmar o corregir a mano la marca de un estudiante (sección 8.5):
    obligatorio para quienes están en 'sin_huella' y para corregir errores."""
    if estado is None:
        raise HTTPException(503, "El servidor todavía no terminó de iniciar.")
    estado.confirmar_manual(datos.estudiante, time.time() - momento_inicio, datos.presente)
    await difundir_estado_panel()
    return {"ok": True}


@app.get("/api/llamado")
async def obtener_llamado(_: None = Depends(exigir_pin)) -> dict:
    if estado is None:
        raise HTTPException(503, "El servidor todavía no terminó de iniciar.")
    candidatos = estado.llamado_vigente_oficial(time.time() - momento_inicio)
    return {"candidatos": candidatos, "reconocimiento_voz_activo": reconocedor_voz is not None}


@app.get("/api/estado")
async def obtener_estado(_: None = Depends(exigir_pin)) -> dict:
    if estado is None:
        raise HTTPException(503, "El servidor todavía no terminó de iniciar.")
    return {**estado.resumen(), "sesion_activa": sesion_activa, "ultimos_eventos": ultimos_eventos[-20:]}


@app.get("/api/canales")
async def obtener_canales(_: None = Depends(exigir_pin)) -> dict:
    return {"canales": gestor_canales.estado_canales()}


@app.get("/api/metricas")
async def obtener_metricas(_: None = Depends(exigir_pin)) -> dict:
    if not metricas_retraso:
        return {"muestras": 0}
    return {
        "muestras": len(metricas_retraso),
        "retraso_promedio_s": round(sum(metricas_retraso) / len(metricas_retraso), 3),
        "retraso_maximo_s": round(max(metricas_retraso), 3),
    }
