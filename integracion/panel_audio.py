# ============================================================
# MODULO AUDIO (asistencia por voz) DENTRO DE LA PAGINA
# El sistema del grupo AUDIO corre aparte en la misma laptop
# (servidor HTTPS en el puerto 8443). Esta seccion lee y maneja
# su API para que todo se vea en un solo panel.
#
# Variables de entorno (las pone INICIAR.bat):
#   SSI_AUDIO_URL  -> https://127.0.0.1:8443
#   SSI_AUDIO_PIN  -> 1234
# ============================================================

import os
import ssl
import json
import time
import urllib.request
from datetime import datetime

import pandas as pd
import streamlit as st

URL_AUDIO = os.environ.get("SSI_AUDIO_URL", "https://127.0.0.1:8443").rstrip("/")
PIN_AUDIO = os.environ.get("SSI_AUDIO_PIN", "1234")
REFRESCO_S = 1

ESTADOS = {
    "presente": ("Presente", "ok"),
    "pendiente": ("Pendiente", "info"),
    "ausente": ("Ausente", "alerta"),
    "sin_huella": ("Sin voz registrada", "info"),
    "dudoso": ("Por confirmar", "alerta"),
}

_SSL = ssl.create_default_context()
_SSL.check_hostname = False
_SSL.verify_mode = ssl.CERT_NONE  # certificado autofirmado del grupo AUDIO


def _api(ruta, datos=None):
    """
    GET (sin datos) o POST (con datos) a la API de AUDIO. None si no responde.
    """

    peticion = urllib.request.Request(
        URL_AUDIO + ruta,
        data=json.dumps(datos).encode() if datos is not None else None,
        headers={"X-Pin": PIN_AUDIO, "Content-Type": "application/json"},
        method="POST" if datos is not None else "GET"
    )

    try:
        with urllib.request.urlopen(peticion, timeout=3, context=_SSL) as respuesta:
            return json.loads(respuesta.read().decode("utf-8"))
    except (OSError, ValueError):
        return None


# Modelo de voz de AUDIO: se entrena con las voces del salon, que son datos
# personales, asi que no viene en el repositorio (README: "Que no viene en el repositorio y como crearlo")
MODELO_AUDIO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "audio", "modelo_asistencia", "salidas", "modelo.joblib")

RUTA_BD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "audio", "servidor", "asistencia.db")


def asistencias_guardadas():
    """Cuantas tomas de asistencia hay guardadas en la base de AUDIO."""

    import sqlite3

    try:
        with sqlite3.connect(f"file:{RUTA_BD}?mode=ro", uri=True) as bd:
            return bd.execute("SELECT COUNT(*) FROM sesiones").fetchone()[0]
    except sqlite3.Error:
        return 0


def lista_asistencia():
    """
    (id, nombre, estado) de todos los alumnos segun AUDIO; presentes primero.
    Lista vacia si AUDIO no esta corriendo.
    """

    datos = _api("/api/estado") or {}
    estados = datos.get("estado_por_estudiante", {})
    return sorted(
        ((e, _nombre(e), v) for e, v in estados.items()),
        key=lambda x: (x[2] != "presente", x[1])
    )


def _nombre(id_estudiante):

    return id_estudiante.replace("_", " ").title()


def _pastilla(estado):

    texto, tipo = ESTADOS.get(estado, (estado, "info"))
    return f"<span class='pastilla p-{tipo}'>{texto}</span>"


def _tarjetas(datos):

    conteo = datos.get("conteo", {})
    total = sum(conteo.values())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Estudiantes", total)
    c2.metric("Presentes", conteo.get("presente", 0))
    c3.metric("Pendientes", conteo.get("pendiente", 0))
    c4.metric("Ausentes", conteo.get("ausente", 0))
    c5.metric("Sin voz registrada", conteo.get("sin_huella", 0))


MEDIDOR_HTML = """
<div id="m"></div>
<style>
  body {margin:0;font-family:"Source Sans Pro",sans-serif;background:transparent;color:#E2E8F0}
  .canal {padding:.55rem .2rem .7rem;border-bottom:1px solid #1F2A40}
  .canal:last-child {border-bottom:0}
  .fila {display:flex;justify-content:space-between;align-items:baseline}
  .nombre {font-weight:600;font-size:.95rem}
  .hz {color:#94A3B8;font-size:.75rem}
  canvas {width:100%;height:46px;display:block;margin:.4rem 0 .3rem}
  .vu {position:relative;height:10px;border-radius:6px;background:#1E293B;overflow:hidden}
  .vu i {position:absolute;inset:0;width:0;border-radius:6px;
         background:linear-gradient(90deg,#14B8A6 0%,#2DD4BF 55%,#FACC15 80%,#F87171 100%);
         background-size:var(--w,100%) 100%}
  .vu b {position:absolute;top:0;bottom:0;width:2px;background:#F8FAFC;left:0;opacity:.9}
  .estado {display:flex;justify-content:space-between;font-size:.8rem;margin-top:.35rem}
  .punto {display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:.35rem;
          background:currentColor;box-shadow:0 0 0 0 currentColor;transition:color .2s}
  .habla .punto {animation:p 1s infinite}
  @keyframes p {0%{box-shadow:0 0 0 0 rgba(45,212,191,.7)}100%{box-shadow:0 0 0 8px rgba(45,212,191,0)}}
  .db {font-variant-numeric:tabular-nums;color:#CBD5E1}
  .vacio {color:#94A3B8;font-size:.85rem;padding:.6rem 0}
</style>
<script>
const URL_NIVEL = "__URL__";
const DB_MIN = -60, DB_VOZ = -40, DB_SAT = -6, HIST = 64;
const canales = {};
const cont = document.getElementById("m");

function aDb(rms) { return Math.max(DB_MIN, 20 * Math.log10(Math.max(rms, 1e-6))); }

function crear(nombre, hz, tipo) {
  const d = document.createElement("div");
  d.className = "canal";
  d.innerHTML = `<div class="fila"><span class="nombre">${tipo === "celular" ? "📱" : "💻"} ${nombre[0].toUpperCase() + nombre.slice(1)}</span>
    <span class="hz">${hz} Hz</span></div><canvas></canvas>
    <div class="vu"><i></i><b></b></div>
    <div class="estado"><span class="txt"><span class="punto"></span><span class="lbl"></span></span>
    <span class="db"></span></div>`;
  cont.appendChild(d);
  return {el: d, objetivo: DB_MIN, actual: DB_MIN, pico: DB_MIN, picoT: 0,
          hist: new Array(HIST).fill(0), activo: true};
}

async function leer() {
  try {
    const r = await fetch(URL_NIVEL, {cache: "no-store"});
    const d = await r.json();
    if (!d.canales || !d.canales.length) {
      cont.innerHTML = `<div class="vacio">${d.sin_audio ? "AUDIO no responde." : "Sin micrófonos conectados."}</div>`;
      for (const k in canales) delete canales[k];
      return;
    }
    if (cont.querySelector(".vacio")) cont.innerHTML = "";
    for (const c of d.canales) {
      const k = c.canal;
      if (!canales[k]) canales[k] = crear(k, c.frecuencia_hz, c.tipo);
      canales[k].objetivo = aDb(c.nivel_rms);
      canales[k].activo = c.ultima_actividad_hace_s < 3;
      canales[k].enUso = c.en_uso !== false;
    }
    const vivos = new Set(d.canales.map(c => c.canal));
    for (const k in canales) if (!vivos.has(k)) { canales[k].el.remove(); delete canales[k]; }
  } catch (e) {}
}

function dibujar(t) {
  for (const k in canales) {
    const c = canales[k];
    // Sube rapido y baja suave, como un vumetro real
    const f = c.objetivo > c.actual ? 0.55 : 0.12;
    c.actual += (c.objetivo - c.actual) * f;
    if (c.actual > c.pico || t - c.picoT > 900) { c.pico = c.actual; c.picoT = t; }

    const pct = (c.actual - DB_MIN) / -DB_MIN;
    const picoPct = (c.pico - DB_MIN) / -DB_MIN;
    const vu = c.el.querySelector(".vu i");
    vu.style.width = (pct * 100).toFixed(1) + "%";
    vu.style.setProperty("--w", (100 / Math.max(pct, 0.01)).toFixed(0) + "%");
    c.el.querySelector(".vu b").style.left = (picoPct * 100).toFixed(1) + "%";

    c.hist.push(pct); c.hist.shift();
    const cv = c.el.querySelector("canvas");
    const w = cv.width = cv.clientWidth * devicePixelRatio;
    const h = cv.height = cv.clientHeight * devicePixelRatio;
    const ctx = cv.getContext("2d");
    const paso = w / HIST, ancho = Math.max(2, paso * 0.6);
    c.hist.forEach((v, i) => {
      const alto = Math.max(2 * devicePixelRatio, v * h);
      const db = DB_MIN + v * -DB_MIN;
      ctx.fillStyle = db >= DB_SAT ? "#F87171" : db >= -20 ? "#FACC15" : db >= DB_VOZ ? "#2DD4BF" : "#334155";
      ctx.globalAlpha = 0.35 + 0.65 * (i / HIST);
      ctx.fillRect(i * paso, (h - alto) / 2, ancho, alto);
    });

    let lbl, color;
    c.el.style.opacity = c.enUso ? 1 : 0.45;
    if (!c.enUso) { lbl = "En pausa: se usan los celulares"; color = "#94A3B8"; }
    else if (!c.activo) { lbl = "Sin señal"; color = "#F87171"; }
    else if (c.actual >= DB_SAT) { lbl = "Saturado: aleja el micrófono"; color = "#F87171"; }
    else if (c.actual >= DB_VOZ) { lbl = "Captando voz"; color = "#2DD4BF"; }
    else { lbl = "Escuchando…"; color = "#94A3B8"; }
    const txt = c.el.querySelector(".txt");
    txt.style.color = color;
    c.el.classList.toggle("habla", lbl === "Captando voz");
    c.el.querySelector(".lbl").textContent = lbl;
    c.el.querySelector(".db").textContent = Math.round(c.actual) + " dB";
  }
  requestAnimationFrame(dibujar);
}

leer(); setInterval(leer, 80); requestAnimationFrame(dibujar);
</script>
"""


def _microfonos_en_vivo(url_nivel):
    """
    Medidor animado en el navegador: consulta el nivel ~12 veces por
    segundo y lo dibuja a 60 fps, sin recargar la pagina.
    """

    import streamlit.components.v1 as components

    if not url_nivel:
        st.caption("Medidor no disponible (servidor de video apagado).")
        return

    html = MEDIDOR_HTML.replace("__URL__", url_nivel)
    if hasattr(st, "iframe"):
        st.iframe(html, height=330)  # Streamlit nuevo: components.html llena el log de avisos
    else:
        components.html(html, height=330, scrolling=True)
    st.caption("Para que reconozca bien: hablar a 30–50 cm; al decir “presente” la barra debe llegar al verde/amarillo.")


def _lista(datos, anfitrion):

    estados = datos.get("estado_por_estudiante", {})
    horas = datos.get("hora_marca", {})

    filas = [
        {
            "Estudiante": _nombre(e),
            "Estado": ESTADOS.get(v, (v,))[0],
            "Marcado": f"min {horas[e] / 60:.1f}" if e in horas else "",
            "_id": e
        }
        for e, v in sorted(estados.items())
    ]

    tabla = pd.DataFrame(filas)
    st.dataframe(tabla.drop(columns="_id"), hide_index=True, width="stretch", height=420)

    if not anfitrion or tabla.empty:
        return

    st.markdown("**Corregir a mano**")
    a, b, c = st.columns([2, 1, 1], vertical_alignment="bottom")
    elegido = a.selectbox("Estudiante", tabla["_id"], format_func=_nombre, label_visibility="collapsed")

    if b.button("Presente", icon=":material/check:", width="stretch"):
        _api("/api/confirmar", {"estudiante": elegido, "presente": True})
        st.rerun()

    if c.button("Ausente", icon=":material/close:", width="stretch"):
        _api("/api/confirmar", {"estudiante": elegido, "presente": False})
        st.rerun()


DECISIONES = {
    "presente": ("Presente", "ok"),
    "dudoso": ("Por confirmar", "alerta"),
    "desconocido": ("Voz desconocida", "info"),
    "repetir": ("No se entendió", "info"),
}


def _ip_local():

    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # misma IP que usa el certificado de AUDIO
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def _link_tunel_audio():

    ruta = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados", "tunel.json")
    try:
        with open(ruta, "r", encoding="utf-8") as f:
            enlace = json.load(f).get("audio")
    except (OSError, ValueError):
        return None
    return f"{enlace}/microfono" if enlace else None


def _qr(link):

    import io
    import qrcode

    imagen = io.BytesIO()
    qrcode.make(link, border=1).save(imagen, format="PNG")
    return imagen.getvalue()


def _conectar_celular():
    """
    Link, PIN y QR para usar celulares como microfono. Por el tunel funciona
    con datos moviles o cualquier wifi y sin aviso de seguridad; en la misma
    wifi tambien sirve el link local.
    """

    puerto = URL_AUDIO.rsplit(":", 1)[-1]
    local = f"https://{_ip_local()}:{puerto}/microfono"
    publico = _link_tunel_audio()
    link = publico or local

    a, b = st.columns([1, 1.6], vertical_alignment="center")
    a.image(_qr(link), width="stretch")
    with b:
        st.code(link, language=None)
        st.markdown(f"PIN: **{PIN_AUDIO}**")
        if publico:
            st.caption("Funciona con datos móviles o cualquier wifi. Pon un nombre distinto en cada celular.")
        else:
            st.caption("Misma wifi: acepta el aviso de seguridad al abrirlo.")

    if publico:
        with st.expander("Link alternativo (misma wifi)"):
            st.code(local, language=None)
            st.caption("Si no abre, el firewall de Windows puede estar bloqueando el puerto 8443: usa el link de arriba.")


def _eventos(datos):
    """
    Eventos del reconocimiento: quien respondio, la decision y la confianza.
    Los "No se entendio" (ruido) se agrupan para no tapar los importantes.
    """

    eventos = list(reversed(datos.get("ultimos_eventos", [])))
    importantes = [e for e in eventos if e.get("decision") != "repetir"]
    ruido = len(eventos) - len(importantes)

    if not importantes:
        st.markdown("<div class='vacio'>Aún no hay respuestas reconocidas.</div>", unsafe_allow_html=True)

    for ev in importantes[:10]:
        texto, tipo = DECISIONES.get(ev.get("decision"), (ev.get("decision", "-"), "info"))
        quien = _nombre(ev["estudiante"]) if ev.get("estudiante") else "—"
        minuto = f"min {ev.get('momento_s', 0) / 60:.1f}"
        canales = ", ".join(
            ("📱 " if c != "laptop" else "💻 ") + c for c in ev.get("canales") or []
        )
        st.markdown(
            f"<span class='pastilla p-{tipo}'>{texto}</span> **{quien}** "
            f"· {ev.get('confianza', 0) * 100:.0f}% · {canales} · `{minuto}`",
            unsafe_allow_html=True
        )

    if ruido:
        st.caption(f":material/hearing: {ruido} sonido(s) sin respuesta clara (ruido o voz baja).")


FRECUENCIA_AVISO = 22050
DURACION_AVISO_S = 10  # lo que dura la campanita + la frase, con margen
CARPETA_VOCES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados", "voces")


def _nombre_corto(id_estudiante):
    """apellido1_apellido2_nombre1_... -> 'Nombre1 Apellido1'."""

    partes = id_estudiante.split("_")
    if len(partes) >= 3:
        return f"{partes[2]} {partes[0]}".title()
    return _nombre(id_estudiante)


def _campanita():

    import numpy as np

    sr = FRECUENCIA_AVISO
    partes = []
    for freq, dur in ((988, 0.14), (1319, 0.14), (1760, 0.32)):
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        tono = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t)
        partes.append(tono * np.exp(-t * 6))
    return np.concatenate(partes) / 1.35


def _voz(texto, ruta):
    """
    Voz de Windows (System.Speech) a un WAV mono de 22 kHz. None si no hay.
    """

    import subprocess
    import numpy as np
    import wave

    if not os.path.exists(ruta):
        os.makedirs(CARPETA_VOCES, exist_ok=True)
        guion = (
            "Add-Type -AssemblyName System.Speech;"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "try{$v=$s.GetInstalledVoices()|?{$_.VoiceInfo.Culture.Name -like 'es*'}|select -First 1;"
            "if($v){$s.SelectVoice($v.VoiceInfo.Name)}}catch{};"
            "$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050,16,1);"
            f"$s.SetOutputToWaveFile('{ruta}',$f);$s.Rate=-1;$s.Volume=100;$s.Speak('{texto}');$s.Dispose()"
        )
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", guion], timeout=20,
                           capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            return None

    try:
        with wave.open(ruta, "rb") as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768.0
    except (OSError, wave.Error, EOFError):
        return None


@st.cache_data(show_spinner=False)
def _sonido_registro(id_estudiante):
    """
    Campanita fuerte + voz lenta: 'Confirmado. <Nombre Apellido>. Asistencia registrada.'
    """

    import io
    import wave
    import numpy as np

    voz = _voz(f"Confirmado. {_nombre_corto(id_estudiante)}. Asistencia registrada.",
               os.path.join(CARPETA_VOCES, f"{id_estudiante}_v3.wav"))

    onda = _campanita()
    if voz is not None and len(voz):
        voz = voz / max(np.abs(voz).max(), 1e-3)
        onda = np.concatenate([onda, np.zeros(int(FRECUENCIA_AVISO * 0.25)), voz])

    # Mas fuerte sin distorsionar: compresion suave (tanh) y al maximo
    onda = np.tanh(onda * 2.2)
    onda = onda / max(np.abs(onda).max(), 1e-3)
    datos = (onda * 0.98 * 32767).astype(np.int16)

    archivo = io.BytesIO()
    with wave.open(archivo, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FRECUENCIA_AVISO)
        w.writeframes(datos.tobytes())
    return archivo.getvalue()


def _avisar_nuevos_presentes(datos):
    """
    Cada vez que AUDIO marca a alguien presente: aviso emergente, cartel
    verde grande y campanita + voz con su nombre. La primera carga solo
    memoriza el estado (no avisa de lo anterior).
    """

    presentes = {e for e, v in datos.get("estado_por_estudiante", {}).items() if v == "presente"}
    vistos = st.session_state.get("presentes_vistos")
    st.session_state["presentes_vistos"] = presentes

    if not presentes:
        st.session_state.pop("ultimo_registro", None)
        return

    nuevos = sorted(presentes - vistos) if vistos is not None else []

    for e in nuevos:
        st.toast(f"**{_nombre(e)}** registrado correctamente", icon=":material/how_to_reg:")

    if nuevos:
        st.session_state["ultimo_registro"] = (nuevos[-1], datetime.now().strftime("%H:%M:%S"), True)
        st.session_state["sonido_aviso"] = (nuevos[-1], time.time())

    # El panel se refresca cada 2 s: el reproductor se mantiene igual en
    # pantalla hasta que termine la frase (si desaparece, el audio se corta)
    sonido = st.session_state.get("sonido_aviso")
    if sonido and time.time() - sonido[1] < DURACION_AVISO_S:
        st.markdown("<style>div[data-testid='stAudio']{display:none}</style>", unsafe_allow_html=True)
        st.audio(_sonido_registro(sonido[0]), format="audio/wav", autoplay=True)
    elif sonido:
        st.session_state.pop("sonido_aviso", None)

    if st.session_state.get("ultimo_registro"):
        ident, hora, recien = st.session_state["ultimo_registro"]
        animacion = "animation:destello 1.2s ease-out 2;" if recien else ""
        st.session_state["ultimo_registro"] = (ident, hora, False)
        st.markdown(f"""
<div style='display:flex;align-items:center;gap:1rem;padding:1rem 1.3rem;margin:.4rem 0 .8rem;
            border-radius:14px;background:linear-gradient(120deg,#065F46,#0F766E);
            border:1px solid #2DD4BF;{animacion}'>
  <span style='font-size:2.2rem;line-height:1'>✅</span>
  <div><div style='color:#CCFBF1;font-size:.85rem'>Registrado correctamente · {hora}</div>
  <div style='color:#F8FAFC;font-size:1.45rem;font-weight:700'>{_nombre(ident)}</div></div>
</div>
<style>@keyframes destello {{0%{{box-shadow:0 0 0 0 rgba(45,212,191,.9);transform:scale(1.02)}}
100%{{box-shadow:0 0 0 18px rgba(45,212,191,0);transform:scale(1)}}}}</style>
""", unsafe_allow_html=True)


def _sesiones_guardadas():
    """
    Tabla de asistencias guardadas: numero, fecha, presentes y faltas.
    """

    import sqlite3

    try:
        with sqlite3.connect(f"file:{RUTA_BD}?mode=ro", uri=True) as bd:
            filas = bd.execute(
                "SELECT s.id, s.inicio_ts, "
                "SUM(m.estado = 'presente'), SUM(m.estado = 'ausente'), COUNT(m.estudiante_id) "
                "FROM sesiones s LEFT JOIN marcas m ON m.sesion_id = s.id GROUP BY s.id ORDER BY s.id"
            ).fetchall()
    except sqlite3.Error:
        return pd.DataFrame()

    return pd.DataFrame([
        {"_id": i, "Asistencia": f"Asistencia {n}",
         "Fecha": datetime.fromtimestamp(ts).strftime("%d/%m/%Y %H:%M") if ts else "",
         "Presentes": int(p or 0), "Faltas": int(a or 0), "Alumnos": int(t or 0)}
        for n, (i, ts, p, a, t) in enumerate(filas, start=1)
    ])


def _detalle_sesion(sesion_id):

    import sqlite3

    with sqlite3.connect(f"file:{RUTA_BD}?mode=ro", uri=True) as bd:
        filas = bd.execute(
            "SELECT apellidos, nombres, estado FROM marcas WHERE sesion_id = ? ORDER BY apellidos",
            (sesion_id,)
        ).fetchall()

    return pd.DataFrame([
        {"Alumno": f"{ap} {no}", "Estado": ESTADOS.get(es, (es,))[0]} for ap, no, es in filas
    ])


def _borrar_sesion(sesion_id):

    import sqlite3

    with sqlite3.connect(RUTA_BD) as bd:
        bd.execute("DELETE FROM marcas WHERE sesion_id = ?", (sesion_id,))
        bd.execute("DELETE FROM sesiones WHERE id = ?", (sesion_id,))


@st.dialog("Borrar asistencia")
def _confirmar_borrar_sesion(sesion_id, titulo):

    st.write(f"Se borrará **{titulo}** con todas sus marcas. Las faltas y asistencias de esa toma "
             "dejarán de contar en el seguimiento. No se puede deshacer.")
    a, b = st.columns(2)
    if a.button("Sí, borrar", type="primary", icon=":material/delete:", width="stretch"):
        _borrar_sesion(sesion_id)
        st.session_state["aviso_borrada"] = titulo
        st.rerun()
    if b.button("Cancelar", width="stretch"):
        st.rerun()


def _historial(anfitrion):
    """
    Historial de asistencias guardadas: ver el detalle y borrar una toma.
    """

    if st.session_state.get("aviso_borrada"):
        st.toast(f"{st.session_state.pop('aviso_borrada')} borrada", icon=":material/delete:")

    tabla = _sesiones_guardadas()

    with st.container(border=True):

        st.markdown("##### :material/history: Historial de asistencias")

        if tabla.empty:
            st.caption("Aún no hay asistencias guardadas. Usa **Guardar asistencia** al terminar de pasar lista.")
            return

        st.dataframe(tabla.drop(columns="_id"), hide_index=True, width="stretch")

        a, b = st.columns([2, 1], vertical_alignment="bottom")
        elegida = a.selectbox("Ver detalle de", tabla["_id"],
                              index=len(tabla) - 1,
                              format_func=lambda i: tabla.loc[tabla["_id"] == i, "Asistencia"].iat[0]
                              + " · " + tabla.loc[tabla["_id"] == i, "Fecha"].iat[0])
        titulo = tabla.loc[tabla["_id"] == elegida, "Asistencia"].iat[0]

        if anfitrion and b.button("Borrar esta asistencia", icon=":material/delete:", width="stretch"):
            _confirmar_borrar_sesion(int(elegida), titulo)

        st.dataframe(_detalle_sesion(int(elegida)), hide_index=True, width="stretch", height=280)


@st.dialog("Reiniciar asistencia")
def _confirmar_reinicio():

    st.write("Todos los estudiantes vuelven a **Pendiente** y se borran los eventos. "
             "Úsalo para practicar antes de la toma real.")
    a, b = st.columns(2)
    if a.button("Sí, reiniciar", type="primary", icon=":material/restart_alt:", width="stretch"):
        if _api("/api/sesion/reiniciar", {}) is None:
            st.error("AUDIO no respondió.")
            return
        st.rerun()
    if b.button("Cancelar", width="stretch"):
        st.rerun()


def mostrar_modulo_audio(anfitrion, url_nivel=None):

    t1, t2 = st.columns([3, 2], vertical_alignment="bottom")

    with t1:
        st.markdown("# :material/record_voice_over: Asistencia por voz")
        st.caption("Módulo AUDIO: el profesor llama el apellido y el sistema reconoce quién responde.")

    datos = _api("/api/estado")

    if datos is None and not os.path.exists(MODELO_AUDIO):
        st.info(
            "Falta el **modelo de voz del salón** (`audio/modelo_asistencia/salidas/modelo.joblib`). "
            "No viene en el repositorio porque se hace con las voces de los alumnos, que son datos "
            "personales. Cada quien lo crea con las voces de su grupo: ver *Qué no viene en el repositorio y cómo crearlo* "
            "en el README.\n\n"
            "Mientras tanto, la voz también funciona en la sección **Video** (asistencia, "
            "transcripción y alertas con el micrófono de la laptop).",
            icon=":material/model_training:"
        )
        return

    if datos is None:
        st.warning(
            f"El sistema de AUDIO no está corriendo ({URL_AUDIO}). Ábrelo con INICIAR.bat "
            "(o `./INICIAR.sh` en Linux/macOS).",
            icon=":material/mic_off:"
        )
        return

    with t2:
        if anfitrion:
            numero = asistencias_guardadas() + 1
            b1, b2, b3 = st.columns([1, 1, 0.55])
            if b1.button(f"Iniciar asistencia {numero}", icon=":material/play_arrow:", type="primary",
                         width="stretch", disabled=datos.get("sesion_activa")):
                _api("/api/sesion/iniciar", {})
                st.rerun()
            if b2.button(f"Guardar asistencia {numero}", icon=":material/save:", width="stretch",
                         disabled=not datos.get("sesion_activa"),
                         help="Guarda la lista (los que no respondieron quedan como falta) y deja todo listo para la siguiente"):
                _api("/api/sesion/terminar", {})
                _api("/api/sesion/reiniciar", {})
                st.session_state["aviso_guardado"] = numero
                st.session_state.pop("presentes_vistos", None)
                st.rerun()
            if b3.button("", icon=":material/restart_alt:", width="stretch",
                         help="Descartar esta toma (no se guarda) y empezar de nuevo"):
                _confirmar_reinicio()

    if st.session_state.get("aviso_guardado"):
        n = st.session_state.pop("aviso_guardado")
        st.toast(f"Asistencia {n} guardada. Lista para la asistencia {n + 1}.", icon=":material/save:")

    total = asistencias_guardadas()
    if total:
        st.caption(f":material/history: Asistencias guardadas: **{total}** · se suman en el seguimiento de cada alumno (Predicciones).")

    _panel_en_vivo(anfitrion, url_nivel)
    _historial(anfitrion)


@st.fragment(run_every=REFRESCO_S)
def _panel_en_vivo(anfitrion, url_nivel):

    datos = _api("/api/estado")

    if datos is None:
        st.error("Se perdió la conexión con AUDIO.")
        return

    _avisar_nuevos_presentes(datos)

    if datos.get("sesion_activa"):
        st.markdown("<span class='vivo'>Sesión de asistencia en curso</span>", unsafe_allow_html=True)
    else:
        st.markdown(_pastilla("pendiente").replace("Pendiente", "Sesión detenida"), unsafe_allow_html=True)

    llamado = (_api("/api/llamado") or {}).get("candidatos") or []
    if llamado:
        st.info("Llamando a: **" + ", ".join(_nombre(c) for c in llamado) + "** · que responda “presente”",
                icon=":material/campaign:")

    _tarjetas(datos)

    c1, c2 = st.columns([1.7, 1])

    with c1, st.container(border=True):
        st.markdown("##### :material/groups: Lista del aula")
        _lista(datos, anfitrion)

    with c2:
        if anfitrion:
            with st.container(border=True):
                st.markdown("##### :material/smartphone: Conectar celular como micrófono")
                _conectar_celular()
        with st.container(border=True):
            st.markdown("##### :material/mic: Micrófonos en vivo")
            _microfonos_en_vivo(url_nivel)
        with st.container(border=True):
            st.markdown("##### :material/format_list_bulleted: Últimos eventos")
            _eventos(datos)
