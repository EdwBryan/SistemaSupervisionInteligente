"""SupervisorAudio: el audio dentro del mismo sistema de video.

Uso (todo lo pesado corre en hilos aparte):

    audio = SupervisorAudio()                 # abre el micrófono del dispositivo
    ...en cada cuadro, después de detectar los objetos:
    audio.actualizar(frame, detecciones)      # cruza voz con lo que ve la cámara; da alertas
    frame = audio.dibujar(frame)              # nombre sobre quien habla + franja de audio
    ...al salir:
    audio.cerrar()

En la página web (app integrada) se usa `dibujar_caras` (solo el nombre sobre la cara) y
`estado()` para mostrar el resto con Streamlit.

Si falta alguna librería o no hay micrófono, el video sigue igual: ningún error del audio
detiene al video.
"""

import csv
import queue
import threading
import time
import traceback
import unicodedata
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from .salida import Salida, guardar_jpg

ROJO, VERDE, AMARILLO, GRIS, BLANCO = (0, 0, 255), (0, 200, 0), (0, 200, 255), (150, 150, 150), (255, 255, 255)

NOMBRES_ALERTA = {
    "voz_con_telefono": "Habla con un telefono a la vista",
    "voz_con_audifonos": "Habla con audifonos puestos",
    "conversacion": "Conversacion durante el examen",
    "voz_fuera_de_camara": "Voz de alguien fuera de camara",
    "voz_ajena": "Voz distinta a la del alumno",
    "suplantacion": "Posible suplantacion de identidad",
}


def ascii(texto) -> str:
    """OpenCV solo dibuja ASCII: sin tildes ni ñ."""
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return t.replace("¿", "").replace("¡", "")


def hora(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


class SupervisorAudio:
    def __init__(self, guardar_alerta=None):
        """guardar_alerta(frame, tipo) -> ruta: cómo guarda las capturas el sistema de video
        (para que las alertas de audio sigan el mismo camino). Por defecto, la de VIDEO."""
        self.activo = False
        self.estado_texto = "Audio: iniciando"
        self.avisos = []
        self.listo = False
        self._guardar_alerta = guardar_alerta
        self._lock = threading.RLock()
        self._contexto = deque()            # (t, objetos, personas, caras, ids_que_hablan)
        self._alertas = queue.Queue()       # alertas que decide el hilo de voz
        self._ultima_alerta = {}
        self._solape = {}
        self._t_prev = None
        self._cuadro = 0
        self._t_boca = 0.0
        self._conv_desde = 0.0              # la voz de antes (asistencia, alerta dada) no cuenta
        self._conv_turnos = deque()         # (t0, t1) de turnos que cuentan como conversación
        self._ultimo_turno = 0.0            # fin del último turno ya procesado
        self._frame = None
        self._ocupado = False
        self._fallos = 0
        self.inicio = time.time()
        self.subtitulos = deque(maxlen=6)   # (t, hablante, texto)
        self.historial_alertas = deque(maxlen=20)
        self.alerta_visible = None
        self.presentes = {}
        self.participacion = {}
        self.bocas = None
        self.captura = None
        self.voces = None
        self.ecapa_ok = self.whisper_ok = False
        self.sesion = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.carpeta = C.RESULTADOS / self.sesion
        try:
            self._iniciar()
        except Exception as e:
            self.activo = False
            self.estado_texto = f"Audio desactivado: {e}"
            print(self.estado_texto)

    def _iniciar(self):
        from .nombres import leer_alumnos
        self.alumnos = leer_alumnos(C.ALUMNOS_CSV)
        self.docente = C.DOCENTE_TXT.read_text(encoding="utf-8").strip() if C.DOCENTE_TXT.exists() else None
        if C.APAGADO:
            self.estado_texto = "Audio apagado (AUDIO_APAGADO=1)"
            return
        from .captura import Captura
        self.captura = Captura()
        self.captura.iniciar()
        try:
            from .boca import Bocas
            self.bocas = Bocas()
        except Exception as e:
            self.avisos.append("sin deteccion de boca")
            print(f"Audio: sin detección de boca ({e})")
        self.salida = Salida(self.carpeta, self.alumnos)
        self.activo = True
        self.estado_texto = f"Mic: {self.captura.fuente}"
        print(f"Audio: micrófono «{self.captura.fuente}», modo {C.MODO}, "
              f"{len(self.alumnos)} alumnos en la lista. Resultados en {self.carpeta}")
        threading.Thread(target=self._hilo_voz, daemon=True).start()

    def _fallo(self, donde):
        """Un error del audio se anota y se sigue: el video no se detiene."""
        self._fallos += 1
        if self._fallos <= 5:
            print(f"Audio: error en {donde} (el video sigue)")
            traceback.print_exc()

    # =====================================================================
    # HILO DEL VIDEO (cada cuadro)
    # =====================================================================
    def actualizar(self, frame, detecciones) -> list[tuple[str, str, str]]:
        """Cruza la voz con lo que ve la cámara. Devuelve las alertas nuevas como
        (tipo, detalle, ruta_captura); ya quedaron guardadas."""
        if not self.activo:
            return []
        try:
            return self._actualizar(frame, detecciones)
        except Exception:
            self._fallo("actualizar")
            return []

    def _actualizar(self, frame, detecciones):
        t = time.time()
        dt = 0.0 if self._t_prev is None else min(t - self._t_prev, 0.5)
        self._t_prev = t
        self._cuadro += 1
        self._frame = frame.copy()
        voz = self.captura.hablando
        if self.bocas is not None and t - self._t_boca >= 1 / C.BOCA_MAX_HZ:
            self._t_boca = t
            try:
                self.bocas.actualizar(frame, voz)
            except Exception as e:
                self.bocas = None
                self.avisos.append("sin deteccion de boca")
                print(f"Audio: se apagó la detección de boca ({e})")
        objetos = {d["clase"] for d in detecciones}
        personas = sum(d["clase"] == "persona" for d in detecciones)
        caras = self.bocas.visibles() if self.bocas else []
        with self._lock:
            self._contexto.append((t, objetos, personas, len(caras), [c.id for c in caras if c.habla]))
            while self._contexto and self._contexto[0][0] < t - 30:
                self._contexto.popleft()

        nuevas = []
        # Voz + objeto de comunicación a la vista, al mismo tiempo.
        for objeto, tipo in C.OBJETOS_COMUNICACION.items():
            if voz and objeto in objetos:
                self._solape[tipo] = self._solape.get(tipo, 0.0) + dt
                if self._solape[tipo] >= C.VOZ_CON_OBJETO_S:
                    nuevas.append((tipo, f"{self._solape[tipo]:.1f} s hablando con {objeto} a la vista"))
                    self._solape[tipo] = 0.0
            elif objeto not in objetos:
                self._solape[tipo] = 0.0
        # Las que decidió el hilo de voz (conversación, voz ajena, fuera de cámara, suplantación).
        while not self._alertas.empty():
            nuevas.append(self._alertas.get_nowait())

        emitidas = []
        for tipo, detalle in nuevas:
            if t - self._ultima_alerta.get(tipo, 0) < C.REPETIR_ALERTA_S:
                continue
            self._ultima_alerta[tipo] = t
            ruta = self._guardar_captura(frame, tipo)
            self.salida.alerta({"hora": hora(t), "tipo": tipo, "detalle": detalle, "captura": ruta})
            texto = f"{NOMBRES_ALERTA.get(tipo, tipo)} ({detalle})"
            with self._lock:
                self.alerta_visible = (t, texto)
                self.historial_alertas.appendleft({"hora": hora(t), "tipo": tipo, "texto": texto, "captura": ruta})
            print(f"ALERTA AUDIO: {tipo} - {detalle}")
            emitidas.append((tipo, detalle, ruta))
        return emitidas

    def _voz_conversacion(self, t) -> float:
        """Segundos de conversación en la ventana: los turnos ya procesados que cuentan (sin
        asistencia ni docente) más la voz en vivo que todavía no se procesó."""
        desde = max(t - C.VENTANA_CONVERSACION_S, self._conv_desde)
        with self._lock:
            hechos = sum(max(0.0, b - max(a, desde)) for a, b in self._conv_turnos)
        return hechos + self.captura.segundos_voz(max(desde, self._ultimo_turno))

    def _contar_conversacion(self, t0, t1):
        """Examen: TIEMPO_ALERTA segundos de voz en la ventana = conversación. Se decide con los
        turnos ya procesados, para no contar la asistencia ni al docente."""
        with self._lock:
            self._conv_turnos.append((t0, t1))
            desde = max(t1 - C.VENTANA_CONVERSACION_S, self._conv_desde)
            while self._conv_turnos and self._conv_turnos[0][1] < desde:
                self._conv_turnos.popleft()
            s = sum(max(0.0, b - max(a, desde)) for a, b in self._conv_turnos)
            if s >= C.TIEMPO_ALERTA:
                self._conv_desde = t1
                self._conv_turnos.clear()
                self._alertas.put(("conversacion", f"{s:.0f} s de voz en {C.VENTANA_CONVERSACION_S} s"))

    def _guardar_captura(self, frame, tipo) -> str:
        """Con la función del sistema de video (misma carpeta de alertas y mismo sonido)."""
        try:
            if self._guardar_alerta is None:
                from modulos.registro import guardar_alerta
                self._guardar_alerta = guardar_alerta
            return str(self._guardar_alerta(frame.copy(), tipo))
        except Exception:
            ruta = self.carpeta / "fotos" / f"alerta_{tipo}_{datetime.now():%H-%M-%S}.jpg"
            guardar_jpg(ruta, frame)
            return str(ruta)

    # =====================================================================
    # HILO DE VOZ (cada turno): quién habló, qué dijo, dónde estaba
    # =====================================================================
    def _hilo_voz(self):
        from .voces import Voces, huella
        try:
            self.voces = Voces.cargar()
            huella(np.zeros(C.FS, dtype=np.float32))        # carga ECAPA
            self.ecapa_ok = True
        except Exception as e:
            self.voces = Voces()
            self.avisos.append("sin huella de voz")
            print(f"Audio: sin huella de voz ({e})")
        try:
            from .nombres import transcribir
            transcribir(np.zeros(C.FS, dtype=np.float32), self.alumnos)  # carga Whisper
            self.whisper_ok = True
        except Exception as e:
            self.avisos.append("sin transcripcion")
            print(f"Audio: sin transcripción ({e})")
        self.listo = True
        while True:
            t0, t1, x = self.captura.turnos.get()
            self._ocupado = True
            try:
                self._turno(t0, t1, x)
            except Exception:
                self._fallo("turno de voz")
            finally:
                self._ocupado = False

    def _contexto_entre(self, t0, t1) -> dict:
        with self._lock:
            ctx = [c for c in self._contexto if t0 - 0.2 <= c[0] <= t1 + 0.2]
        if not ctx:
            return {"objetos": set(), "personas": 0, "caras": 0, "habla": None, "frac_boca": 0.0}
        cuenta = {}
        for c in ctx:
            for i in c[4]:
                cuenta[i] = cuenta.get(i, 0) + 1
        habla = max(cuenta, key=cuenta.get) if cuenta else None
        return {"objetos": set().union(*(c[1] for c in ctx)), "personas": max(c[2] for c in ctx),
                "caras": max(c[3] for c in ctx),
                "habla": habla if habla and cuenta[habla] >= 0.2 * len(ctx) else None,
                "frac_boca": sum(bool(c[4]) for c in ctx) / len(ctx)}

    def _identidad(self, v, txt) -> tuple[dict, str | None, list]:
        """A quién se atribuye el turno, si da asistencia (y cómo) y alertas de identidad."""
        from .voces import anonima
        alertas = []
        nombrado = txt["nombres"][0][0] if len(txt["nombres"]) == 1 else None

        if v is None:       # sin ECAPA: solo el texto
            if nombrado and (txt["presente"] or C.MODO == "examen"):
                return ({"codigo": nombrado["codigo"], "nombre": nombrado["nombre"], "similitud": "",
                         "decision": "nombre"}, "nombre", alertas)
            return {"codigo": "voz", "nombre": "Voz", "similitud": "", "decision": "sin_huella"}, None, alertas

        q = self.voces.quien(v)
        if self.docente and q["codigo"] == self.docente:
            return q, None, alertas            # el docente llama nombres: no es asistencia

        se_presenta = nombrado and (txt["presente"] or C.MODO == "examen")
        if se_presenta:
            cod_n, nom_n = nombrado["codigo"], nombrado["nombre"]
            conf = self.voces.confirma(v, cod_n)                       # su huella guardada
            ses = self.voces.sesion.get(cod_n)
            sim_ses = float(ses.media @ v) if ses else None            # su voz en esta sesión
            if q["codigo"] == cod_n or self.voces.llamado_ok(v, cod_n):
                sim = conf if conf is not None else sim_ses
                return ({"codigo": cod_n, "nombre": nom_n, "similitud": round(sim or q["similitud"], 3),
                         "decision": "huella" if conf is not None else "sesion"}, "nombre y voz", alertas)
            if q["decision"] == "huella":
                alertas.append(("suplantacion", f"dice ser {nom_n} pero la voz es de {q['nombre']}"))
                return q, None, alertas
            if sim_ses is not None and sim_ses < C.VOZ_AJENA:
                alertas.append(("suplantacion", f"otra voz dice ser {nom_n} (parecido {sim_ses:.2f})"))
                return q, None, alertas
            if q["decision"] == "sesion" and not anonima(q["codigo"]) and q["similitud"] >= C.MISMA_VOZ:
                alertas.append(("suplantacion", f"la voz de {q['nombre']} dice ser {nom_n}"))
                return q, None, alertas
            if conf is not None and conf < C.HUELLA_NO_ES:
                alertas.append(("suplantacion", f"dice ser {nom_n} pero su voz no se parece ({conf:.2f})"))
                return q, None, alertas
            # Se le cree al nombre. Si era una voz anónima de la sesión, ahora tiene nombre.
            if q["decision"] == "sesion" and anonima(q["codigo"]):
                self.voces.renombrar(q["codigo"], cod_n, nom_n)
            como = "nombre" if conf is None else "nombre (voz no confirmada)"
            return ({"codigo": cod_n, "nombre": nom_n, "similitud": round(conf if conf is not None else q["similitud"], 3),
                     "decision": "nombre"}, como, alertas)

        if txt["presente"] and (q["decision"] == "huella" or not self.alumnos):
            return q, "voz", alertas
        return q, None, alertas

    def _turno(self, t0, t1, x):
        from .nombres import transcribir
        from .voces import anonima, huella
        dur = t1 - t0
        ctx = self._contexto_entre(t0, t1)
        txt = {"texto": "", "presente": False, "nombres": []}
        if self.whisper_ok and self.captura.turnos.qsize() < C.MAX_COLA_TRANSCRIBIR:
            txt = transcribir(x, self.alumnos)
        v = huella(x) if self.ecapa_ok else None
        q, como, alertas = self._identidad(v, txt)
        if q["codigo"] is None:                 # voz nueva en la sesión
            q["codigo"], q["nombre"] = self.voces.nueva_anonima()
        if v is not None:
            self.voces.sumar(q["codigo"], q["nombre"], v)
        if como:
            self._marcar(q, como, t0, ctx)
        es_docente = bool(self.docente) and q["codigo"] == self.docente

        # ---- Dónde estaba quien habló (boca en cámara) ----
        if self.bocas is None:
            origen = "sin_dato"
        elif ctx["caras"] == 0:
            origen = "sin_cara"
        elif ctx["habla"] is not None or ctx["frac_boca"] >= 0.2:
            origen = "en_camara"
        else:
            origen = "fuera_de_camara"
        if ctx["habla"] is not None and self.bocas is not None:
            for c in list(self.bocas.caras):
                if c.id == ctx["habla"]:
                    c.nombre = q["nombre"]

        # ---- Alertas que dependen de quién es ----
        if C.MODO == "examen" and not es_docente and not como and not txt["presente"]:
            self._contar_conversacion(t0, t1)
        self._ultimo_turno = max(self._ultimo_turno, t1)
        if C.MODO == "examen" and not es_docente and dur >= 1.0:
            if origen == "fuera_de_camara":
                alertas.append(("voz_fuera_de_camara", f"{dur:.1f} s de voz y nadie en camara mueve la boca"))
            if v is not None and self.presentes and q["codigo"] not in self.presentes and dur >= C.VOZ_AJENA_MIN_S:
                refs = [float(self.voces.sesion[c].media @ v) for c in self.presentes if c in self.voces.sesion]
                if refs and max(refs) < C.VOZ_AJENA:
                    alertas.append(("voz_ajena", f"{q['nombre']}, parecido {max(refs):.2f} con quien dio asistencia"))
        for a in alertas:
            self._alertas.put(a)

        # ---- Salidas ----
        no_permitidos = sorted(ctx["objetos"] - {"persona", "mochila", "laptop"})
        palabras = len(txt["texto"].split())
        self.salida.voz({
            "hora_inicio": hora(t0), "hora_fin": hora(t1), "duracion_s": round(dur, 2),
            "codigo": q["codigo"], "hablante": q["nombre"], "similitud": q["similitud"],
            "decision": q["decision"], "texto": txt["texto"], "palabras": palabras,
            "dijo_presente": int(txt["presente"]), "personas_en_camara": ctx["personas"],
            "caras_en_camara": ctx["caras"], "boca_que_habla": ctx["habla"] or "", "origen": origen,
            "objetos_no_permitidos": " ".join(no_permitidos), "alerta": " ".join(a for a, _ in alertas),
            "procesado_s": round(time.time() - t1, 2)})
        with self._lock:
            p = self.participacion.setdefault(q["codigo"], {
                "codigo": q["codigo"], "nombre": q["nombre"], "intervenciones": 0,
                "segundos_hablados": 0.0, "palabras": 0, "primera": hora(t0)})
            p.update(nombre=q["nombre"], ultima=hora(t1), intervenciones=p["intervenciones"] + 1,
                     segundos_hablados=round(p["segundos_hablados"] + dur, 2), palabras=p["palabras"] + palabras)
            # Si una voz anónima resultó ser un alumno, se le pasa lo que ya había hablado.
            for viejo in [c for c in self.participacion if anonima(c) and c not in self.voces.sesion]:
                r = self.participacion.pop(viejo)
                d = self.participacion[q["codigo"]]
                d.update(intervenciones=d["intervenciones"] + r["intervenciones"], primera=r["primera"],
                         segundos_hablados=round(d["segundos_hablados"] + r["segundos_hablados"], 2),
                         palabras=d["palabras"] + r["palabras"])
            self.salida.escribir_participacion(dict(self.participacion))
            if txt["texto"]:
                self.subtitulos.append((time.time(), q["nombre"], txt["texto"]))

    def _marcar(self, quien, como, t, ctx):
        with self._lock:
            if quien["codigo"] in self.presentes:
                return
            foto = ""
            if self._frame is not None:
                foto = str(self.carpeta / "fotos" / f"asistencia_{quien['codigo']}.jpg")
                guardar_jpg(foto, self._recorte_cara(self._frame, ctx["habla"]))
            self.presentes[quien["codigo"]] = {
                "codigo": quien["codigo"], "nombre": quien["nombre"], "estado": "presente", "hora": hora(t),
                "como": como, "similitud": quien["similitud"], "foto": foto}
            self.salida.escribir_asistencia(dict(self.presentes))
        print(f"ASISTENCIA: {quien['nombre']} ({como})")

    def _recorte_cara(self, frame, id_cara):
        """La foto de asistencia: la cara que movía la boca, con margen; si no, el cuadro entero."""
        if self.bocas is None or id_cara is None:
            return frame
        for c in list(self.bocas.caras):
            if c.id == id_cara:
                x1, y1, x2, y2 = c.caja
                m = int(0.4 * (x2 - x1))
                h, w = frame.shape[:2]
                return frame[max(0, y1 - m):min(h, y2 + m), max(0, x1 - m):min(w, x2 + m)]
        return frame

    # =====================================================================
    # ESTADO (para la página web) Y DIBUJO (para la ventana de OpenCV)
    # =====================================================================
    def estado(self) -> dict:
        """Todo lo que muestra el panel, en un diccionario (copia segura entre hilos)."""
        t = time.time()
        if not self.activo:
            return {"activo": False, "mensaje": self.estado_texto}
        with self._lock:
            return {
                "activo": True, "mensaje": self.estado_texto, "listo": self.listo, "avisos": list(self.avisos),
                "modo": C.MODO, "nivel_db": self.captura.nivel_db, "hablando": self.captura.hablando,
                "sin_senal": (self.captura.nivel_db < -85 and t - self.inicio > 5
                              and not self.captura.archivo_terminado),
                "voz_s": self._voz_conversacion(t) if C.MODO == "examen" else None,
                "tiempo_alerta": C.TIEMPO_ALERTA,
                "quien_habla": [c.nombre or "?" for c in (self.bocas.visibles() if self.bocas else [])
                                if c.habla and self.captura.hablando],
                "presentes": list(self.presentes.values()), "total_lista": len(self.alumnos),
                "subtitulos": [(hora(ts), q, s) for ts, q, s in self.subtitulos],
                "participacion": sorted(self.participacion.values(), key=lambda r: -r["segundos_hablados"]),
                "alertas": list(self.historial_alertas), "carpeta": str(self.carpeta),
            }

    def dibujar_caras(self, frame, con_nombre=True):
        """Recuadro verde sobre la cara que mueve la boca mientras se oye voz, con su nombre
        (con_nombre=False cuando las caras se muestran difuminadas por privacidad)."""
        if not self.activo or self.bocas is None:
            return frame
        try:
            hablando = self.captura.hablando
            for c in self.bocas.visibles():
                x1, y1, x2, y2 = c.caja
                if c.habla and hablando:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), VERDE, 2)
                    texto = f"Habla: {c.nombre or '?'}" if con_nombre else "Habla"
                    cv2.putText(frame, ascii(texto), (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, VERDE, 2, cv2.LINE_AA)
                elif c.nombre and con_nombre:
                    cv2.putText(frame, ascii(c.nombre.split()[0]), (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRIS, 1, cv2.LINE_AA)
        except Exception:
            self._fallo("dibujar_caras")
        return frame

    def dibujar(self, frame):
        """Nombre sobre la cara que habla y franja de audio debajo del video."""
        try:
            return self._dibujar(self.dibujar_caras(frame))
        except Exception:
            self._fallo("dibujar")
            return frame

    def _dibujar(self, frame):
        e = self.estado()
        h, w = frame.shape[:2]
        panel = np.full((112, w, 3), 30, dtype=np.uint8)
        f, s = cv2.FONT_HERSHEY_SIMPLEX, 0.5

        def escribir(texto, x, y, color=BLANCO, escala=s, grosor=1):
            texto = ascii(texto)
            while len(texto) > 4 and cv2.getTextSize(texto, f, escala, grosor)[0][0] > w - x - 8:
                texto = texto[:-4] + "..."
            cv2.putText(panel, texto, (x, y), f, escala, color, grosor, cv2.LINE_AA)

        if not e["activo"]:
            escribir(e["mensaje"], 10, 25, GRIS)
            return np.vstack([frame, panel])

        # Fila 1: nivel del micrófono, voz y contador (como el «Tiempo: Xs / 5s» del video)
        nivel = float(np.clip((e["nivel_db"] + 60) / 60, 0, 1))
        cv2.rectangle(panel, (10, 10), (130, 24), GRIS, 1)
        cv2.rectangle(panel, (11, 11), (11 + int(118 * nivel), 23), VERDE if nivel < 0.85 else ROJO, -1)
        if e["hablando"]:
            cv2.circle(panel, (148, 17), 6, ROJO, -1)
            escribir("VOZ", 160, 22, ROJO, grosor=2)
        else:
            escribir("silencio", 160, 22, GRIS)
        if e["voz_s"] is not None:
            escribir(f"Voz: {int(e['voz_s'])}s / {e['tiempo_alerta']}s", 240, 22,
                     ROJO if e["voz_s"] >= e["tiempo_alerta"] else VERDE)
        estado = "cargando modelos de voz..." if not e["listo"] else "; ".join(e["avisos"]) or e["modo"]
        if e["sin_senal"]:
            estado = "mic sin senal: revisa AUDIO_MIC"
        escribir(estado, 400, 22, AMARILLO if not e["listo"] or e["avisos"] or e["sin_senal"] else GRIS, 0.42)

        # Fila 2: asistencia
        if e["presentes"]:
            txt = ", ".join(f"{p['nombre']} {p['hora'][:5]}" for p in e["presentes"][-2:])
            total = f" ({len(e['presentes'])}/{e['total_lista']})" if e["total_lista"] else ""
            escribir(f"Asistencia{total}: {txt}", 10, 48, VERDE)
        else:
            escribir("Asistencia: diga su nombre y 'presente'", 10, 48, AMARILLO)

        # Fila 3: subtítulo
        if self.subtitulos and time.time() - self.subtitulos[-1][0] < 12:
            _, quien, texto = self.subtitulos[-1]
            escribir(f"{quien}: {texto}", 10, 74)

        # Fila 4: última alerta de audio
        if self.alerta_visible and time.time() - self.alerta_visible[0] < 8:
            escribir(f"ALERTA: {self.alerta_visible[1]}", 10, 100, ROJO, 0.5, 2)
        return np.vstack([frame, panel])

    # =====================================================================
    # CIERRE
    # =====================================================================
    def cerrar(self):
        if not self.activo:
            return
        self.activo = False
        self.captura.cerrar()
        # Que no se pierda el último turno: se espera a que termine de procesarse (máx. 15 s).
        limite = time.time() + 15
        if self.listo and (not self.captura.turnos.empty() or self._ocupado):
            print("Audio: terminando de procesar la última voz...")
        while self.listo and (not self.captura.turnos.empty() or self._ocupado) and time.time() < limite:
            time.sleep(0.1)
        with self._lock:
            self.salida.escribir_asistencia(dict(self.presentes))
            self.salida.escribir_participacion(dict(self.participacion))
            self._resumen_sesion()
        print(f"Audio: resultados en {self.carpeta}")

    def _resumen_sesion(self):
        """Una fila por sesión (y otra por persona) en CSV que se acumulan entre sesiones:
        así se compara qué clase o examen tuvo más participación."""
        fin = time.time()
        alertas = sum(1 for _ in open(self.carpeta / "alertas_audio.csv", encoding="utf-8-sig")) - 1
        fila = {"sesion": self.sesion, "curso": C.CURSO, "modo": C.MODO, "inicio": hora(self.inicio),
                "fin": hora(fin), "minutos": round((fin - self.inicio) / 60, 1),
                "presentes": len(self.presentes), "en_lista": len(self.alumnos),
                "personas_que_hablaron": len(self.participacion),
                "intervenciones": sum(p["intervenciones"] for p in self.participacion.values()),
                "segundos_hablados": round(sum(p["segundos_hablados"] for p in self.participacion.values()), 1),
                "palabras": sum(p["palabras"] for p in self.participacion.values()), "alertas": alertas}
        _agregar_csv(C.RESULTADOS / "resumen_sesiones.csv", fila)
        for p in self.participacion.values():
            _agregar_csv(C.RESULTADOS / "participacion_historial.csv",
                         {"sesion": self.sesion, "curso": C.CURSO, **{k: p.get(k, "") for k in
                          ("codigo", "nombre", "intervenciones", "segundos_hablados", "palabras")},
                          "asistio": int(p["codigo"] in self.presentes)})


def _agregar_csv(ruta: Path, fila: dict):
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8-sig" if nuevo else "utf-8") as f:
        w = csv.DictWriter(f, list(fila))
        if nuevo:
            w.writeheader()
        w.writerow(fila)
