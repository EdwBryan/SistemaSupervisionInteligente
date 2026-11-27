# ============================================================
# SEGUIMIENTO DEL ALUMNO (al final de PREDICCIONES)
# Junta lo que ya saben los modulos:
#   - PREDICCION: alertas que el docente CONFIRMO o marco como falsas
#   - AUDIO: faltas y asistencias de todas las sesiones guardadas
# y lo muestra de forma simple: un termometro con carita feliz arriba
# (aprueba) y carita triste abajo (jala), mas un grafico por fecha.
#
# Es una estimacion para orientar al docente, NO una nota real.
# ============================================================

import os
import sqlite3
from collections import Counter

import pandas as pd
import streamlit as st

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_BD_AUDIO = os.path.join(RAIZ, "audio", "servidor", "asistencia.db")

# Riesgo de jalar en %: 0 = va aprobando, 100 = jala
RIESGO_POR_ALERTA = 15  # cada alerta confirmada
RIESGO_POR_FALTA = 8    # cada falta en asistencia
BAJA_POR_ASISTENCIA = 5 # cada asistencia ayuda a aprobar
LIMITE_JALAR = 50       # desde aqui se considera que va a jalar
RUTA_ALUMNOS = os.path.join(RAIZ, "audio", "modelo_asistencia", "datos", "estudiantes.csv")

CAMBIO = {"Alerta confirmada": RIESGO_POR_ALERTA, "Falta": RIESGO_POR_FALTA, "Asistencia": -BAJA_POR_ASISTENCIA}


def _recorrer(eventos):
    """Riesgo acumulado evento por evento (siempre entre 0 y 100)."""

    riesgo, pasos = 0, []
    for ev in sorted(eventos, key=lambda e: e["fecha"]):
        riesgo = max(0, min(100, riesgo + CAMBIO[ev["tipo"]]))
        pasos.append((ev, riesgo))
    return pasos


def _asistencia(alumno_id):
    """
    (faltas, asistencias, filas por fecha) desde la base de AUDIO.
    """

    if not os.path.exists(RUTA_BD_AUDIO):
        return 0, 0, []

    try:
        with sqlite3.connect(f"file:{RUTA_BD_AUDIO}?mode=ro", uri=True) as bd:
            filas = bd.execute(
                "SELECT s.inicio_ts, m.estado FROM marcas m JOIN sesiones s ON s.id = m.sesion_id "
                "WHERE m.estudiante_id = ?", (alumno_id,)
            ).fetchall()
    except sqlite3.Error:
        return 0, 0, []

    conteo = Counter(estado for _, estado in filas)
    por_fecha = [
        {"fecha": pd.to_datetime(ts, unit="s"), "tipo": "Falta" if estado == "ausente" else "Asistencia"}
        for ts, estado in filas if estado in ("ausente", "presente")
    ]
    return conteo.get("ausente", 0), conteo.get("presente", 0), por_fecha


def _alertas(alumno_id, predicciones):

    confirmadas, falsas, por_fecha = 0, 0, []

    for p in predicciones:
        for e in p.get("estudiantes", []):
            revision = e.get("revision") or {}
            if revision.get("alumno_id") != alumno_id:
                continue
            if revision.get("veredicto") == "confirmado":
                confirmadas += 1
                fecha = pd.to_datetime(p.get("timestamp") or p.get("generado"), errors="coerce")
                if pd.notna(fecha):
                    por_fecha.append({"fecha": fecha, "tipo": "Alerta confirmada"})
            elif revision.get("veredicto") == "falsa_alarma":
                falsas += 1

    return confirmadas, falsas, por_fecha


def _grafico_riesgo(eventos, nombre):
    """
    Linea en el tiempo: cada alerta confirmada o falta sube el riesgo.
    Arriba la zona JALAR (carita triste), abajo APROBAR (carita feliz).
    """

    import altair as alt

    puntos = [{"paso": 0, "riesgo": 0, "fecha": "Inicio", "tipo": "Inicio"}]
    riesgo = 0

    for i, (ev, riesgo) in enumerate(_recorrer(eventos), start=1):
        puntos.append({"paso": i, "riesgo": riesgo, "fecha": ev["fecha"].strftime("%d/%m %H:%M"), "tipo": ev["tipo"]})

    datos = pd.DataFrame(puntos)
    ultimo = datos.iloc[[-1]].assign(etiqueta=f"{nombre.split()[2].title() if len(nombre.split()) > 2 else nombre} · {riesgo}%")
    ancho_x = alt.Scale(domain=[0, max(len(puntos) - 1, 1) + 0.6])
    eje_y = alt.Scale(domain=[0, 100])

    zonas = pd.DataFrame([
        {"desde": LIMITE_JALAR, "hasta": 100, "zona": "jalar"},
        {"desde": 0, "hasta": LIMITE_JALAR, "zona": "aprobar"},
    ])
    fondo = alt.Chart(zonas).mark_rect(opacity=0.18).encode(
        y=alt.Y("desde:Q", scale=eje_y), y2="hasta:Q",
        color=alt.Color("zona:N", scale=alt.Scale(domain=["jalar", "aprobar"], range=["#F87171", "#2DD4BF"]),
                        legend=None)
    )
    textos = alt.Chart(pd.DataFrame([
        {"y": 88, "t": "JALAR 😢", "c": "#FCA5A5"},
        {"y": 12, "t": "APROBAR 😊", "c": "#99F6E4"},
    ])).mark_text(align="left", dx=8, fontSize=20, fontWeight="bold").encode(
        x=alt.value(0), y=alt.Y("y:Q", scale=eje_y), text="t:N", color=alt.Color("c:N", scale=None)
    )
    limite = alt.Chart(pd.DataFrame([{"y": LIMITE_JALAR}])).mark_rule(strokeDash=[6, 4], color="#E2E8F0",
                                                                       opacity=0.6).encode(y="y:Q")

    color_linea = "#F87171" if riesgo >= LIMITE_JALAR else "#2DD4BF"
    linea = alt.Chart(datos).mark_line(strokeWidth=3, color=color_linea, interpolate="monotone").encode(
        x=alt.X("paso:Q", scale=ancho_x, title="Eventos en el tiempo →", axis=alt.Axis(tickMinStep=1, labels=False)),
        y=alt.Y("riesgo:Q", scale=eje_y, title="Riesgo de jalar (%)")
    )
    circulos = alt.Chart(datos).mark_circle(size=140, stroke="#0B1220", strokeWidth=2).encode(
        x="paso:Q", y="riesgo:Q",
        color=alt.Color("tipo:N", scale=alt.Scale(domain=["Inicio", "Alerta confirmada", "Falta", "Asistencia"],
                                                  range=["#94A3B8", "#F87171", "#FACC15", "#2DD4BF"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("fecha:N", title="Fecha"), alt.Tooltip("tipo:N", title="Evento"),
                 alt.Tooltip("riesgo:Q", title="Riesgo %")]
    )
    nombre_txt = alt.Chart(ultimo).mark_text(dy=-18, fontSize=14, fontWeight="bold", color="#F8FAFC").encode(
        x="paso:Q", y="riesgo:Q", text="etiqueta:N"
    )

    return (fondo + limite + textos + linea + circulos + nombre_txt).properties(height=320).configure_view(
        strokeWidth=0).configure_axis(gridColor="#1F2A40", labelColor="#94A3B8", titleColor="#94A3B8")


def _alumnos():
    """(id, nombre corto) de la lista oficial del curso (la misma de AUDIO)."""

    try:
        tabla = pd.read_csv(RUTA_ALUMNOS, encoding="utf-8-sig")
    except (OSError, ValueError):
        return []

    return [
        (f["id"], f"{str(f['nombres']).split()[0]} {str(f['apellidos']).split()[0]}".title())
        for _, f in tabla.iterrows()
    ]


def riesgo_del_salon(predicciones):
    """Riesgo actual de cada alumno de la lista, con sus conteos."""

    filas = []
    for alumno_id, corto in _alumnos():
        confirmadas, _, ev_alertas = _alertas(alumno_id, predicciones)
        faltas, asistencias, ev_lista = _asistencia(alumno_id)
        pasos = _recorrer(ev_alertas + ev_lista)
        filas.append({
            "id": alumno_id, "alumno": corto, "riesgo": pasos[-1][1] if pasos else 0,
            "alertas": confirmadas, "faltas": faltas, "asistencias": asistencias
        })
    return pd.DataFrame(filas)


def _grafico_salon(tabla, seleccionado):
    """
    Todo el salon: cada alumno es un punto. Fondo en degradado de JALAR
    (arriba, rojo) a APROBAR (abajo, verde). Clic en un punto = elegirlo.
    """

    import altair as alt

    datos = tabla.sort_values(["riesgo", "alumno"]).reset_index(drop=True)
    datos["orden"] = datos.index
    datos["elegido"] = datos["id"] == seleccionado
    datos["mostrar_nombre"] = datos["elegido"] | (datos["riesgo"] >= LIMITE_JALAR)
    datos["estado"] = datos["riesgo"].apply(lambda r: "Tendencia a jalar" if r >= LIMITE_JALAR else "Va aprobando")
    datos["etiqueta"] = datos.apply(lambda f: f"{f['alumno']}  {f['riesgo']:.0f}%", axis=1)

    ancho = max(len(datos) - 1, 1)
    derecha = ancho + max(4, ancho * 0.24)
    eje_x = alt.Scale(domain=[-0.8, derecha], nice=False)
    eje_y = alt.Scale(domain=[-7, 107], nice=False)
    seleccion = alt.selection_point(name="alumno", fields=["id"], on="click", empty=False)

    fondo = alt.Chart(pd.DataFrame({"x": [-0.8, derecha], "y": [107, 107], "y0": [-7, -7]})).mark_area(
        opacity=0.55, strokeWidth=0, line=False,
        color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=0, y2=1, stops=[
            alt.GradientStop(color="#7F1D1D", offset=0),
            alt.GradientStop(color="#3B1D2A", offset=0.42),
            alt.GradientStop(color="#0B1220", offset=0.5),
            alt.GradientStop(color="#0F3B3A", offset=0.6),
            alt.GradientStop(color="#115E59", offset=1),
        ])
    ).encode(x=alt.X("x:Q", scale=eje_x, axis=None), y=alt.Y("y:Q", scale=eje_y, axis=None), y2="y0:Q")

    limite = alt.Chart(pd.DataFrame([{"y": LIMITE_JALAR}])).mark_rule(
        strokeDash=[2, 6], strokeWidth=1.5, color="#F8FAFC", opacity=0.45
    ).encode(y=alt.Y("y:Q", scale=eje_y))

    rotulos = alt.Chart(pd.DataFrame([
        {"x": -0.8, "y": 94, "t": "😢  JALAR", "c": "#FECACA"},
        {"x": -0.8, "y": 30, "t": "😊  APROBAR", "c": "#CCFBF1"},
    ])).mark_text(align="left", dx=14, fontSize=20, fontWeight="bold").encode(
        x=alt.X("x:Q", scale=eje_x, axis=None), y=alt.Y("y:Q", scale=eje_y), text="t:N", color=alt.Color("c:N", scale=None)
    )
    rotulo_limite = alt.Chart(pd.DataFrame([{"y": LIMITE_JALAR + 3.5, "t": f"límite {LIMITE_JALAR}%"}])).mark_text(
        align="right", dx=-10, fontSize=12, color="#94A3B8"
    ).encode(x=alt.value("width"), y=alt.Y("y:Q", scale=eje_y), text="t:N")

    base = alt.Chart(datos).encode(
        x=alt.X("orden:Q", scale=eje_x, axis=None),
        y=alt.Y("riesgo:Q", scale=eje_y,
                axis=alt.Axis(values=[0, 25, 50, 75, 100], format=".0f", title=None, labelExpr="datum.value + '%'",
                              domain=False, ticks=False, grid=False, labelPadding=8, labelColor="#64748B")),
        tooltip=[alt.Tooltip("alumno:N", title="Alumno"), alt.Tooltip("riesgo:Q", title="Riesgo %", format=".0f"),
                 alt.Tooltip("alertas:Q", title="Alertas confirmadas"), alt.Tooltip("faltas:Q", title="Faltas"),
                 alt.Tooltip("asistencias:Q", title="Asistencias")]
    )
    color = alt.Color("estado:N", scale=alt.Scale(domain=["Tendencia a jalar", "Va aprobando"],
                                                  range=["#FB7185", "#5EEAD4"]), legend=None)

    # Curva del salon: une a todos los alumnos de menor a mayor riesgo
    relleno = base.mark_area(interpolate="monotone", opacity=0.35, line=False, color=alt.Gradient(
        gradient="linear", x1=1, x2=1, y1=1, y2=0, stops=[
            alt.GradientStop(color="rgba(94,234,212,0)", offset=0),
            alt.GradientStop(color="rgba(94,234,212,.25)", offset=0.5),
            alt.GradientStop(color="rgba(251,113,133,.55)", offset=1),
        ])).encode(y2=alt.datum(-7), tooltip=alt.value(None))
    curva = base.mark_line(interpolate="monotone", strokeWidth=3.5, strokeCap="round", color=alt.Gradient(
        gradient="linear", x1=0, x2=1, y1=0, y2=0, stops=[
            alt.GradientStop(color="#5EEAD4", offset=0),
            alt.GradientStop(color="#A78BFA", offset=0.7),
            alt.GradientStop(color="#FB7185", offset=1),
        ])).encode(tooltip=alt.value(None))

    halo = base.mark_circle(opacity=0.22).encode(
        color=color, size=alt.condition("datum.elegido", alt.value(1800), alt.value(650))
    )
    puntos = base.mark_circle(opacity=1, stroke="#0B1220", strokeWidth=2.5, cursor="pointer").encode(
        color=color,
        size=alt.condition("datum.elegido", alt.value(420), alt.value(200))
    ).add_params(seleccion)
    anillo = base.transform_filter("datum.elegido").mark_circle(
        size=900, filled=False, stroke="#FDE68A", strokeWidth=3
    )
    nombres = base.transform_filter("datum.mostrar_nombre").mark_text(
        align="left", dx=18, dy=-14, fontSize=15, fontWeight=700
    ).encode(
        text="etiqueta:N",
        color=alt.condition("datum.elegido", alt.value("#FDE68A"), alt.value("#F1F5F9"))
    )

    return (fondo + limite + rotulos + rotulo_limite + relleno + curva + halo + anillo + puntos + nombres).properties(
        height=520, padding={"left": 4, "right": 4, "top": 10, "bottom": 6}
    ).configure_view(strokeWidth=0, fill="#0B1220").configure_axis(grid=False).configure(background="#0B1220")


def mostrar_seguimiento(alumno_id, nombre, predicciones):
    """
    Solo esta parte se recarga al hacer clic en un alumno (fragmento),
    asi no se vuelven a dibujar la foto ni el resto de PREDICCIONES.
    """

    # Resumen liviano de las revisiones (lo unico que usan los graficos)
    revisiones = tuple(
        (e["revision"].get("alumno_id"), e["revision"].get("veredicto"),
         str(p.get("timestamp") or p.get("generado")))
        for p in predicciones for e in p.get("estudiantes", []) if e.get("revision")
    )
    _seguimiento(alumno_id, nombre, revisiones)


@st.cache_data(ttl=5, show_spinner=False)
def _tabla_salon(revisiones):

    return riesgo_del_salon(_como_predicciones(revisiones))


def _como_predicciones(revisiones):

    return [
        {"timestamp": fecha, "estudiantes": [{"revision": {"alumno_id": a, "veredicto": v}}]}
        for a, v, fecha in revisiones
    ]


@st.fragment
def _seguimiento(alumno_id, nombre, revisiones):

    predicciones = _como_predicciones(revisiones)
    tabla = _tabla_salon(revisiones)

    # Alumno a seguir: el que se haga clic en el grafico; si no, el de la captura
    clave = "salon_clic"
    elegido = st.session_state.get(clave) or alumno_id

    with st.container(border=True):

        t1, t2 = st.columns([3, 2], vertical_alignment="bottom")
        t1.markdown("##### :material/groups: Riesgo de todo el salón")
        t2.caption("Haz clic en un alumno para ver su seguimiento ↓")

        if tabla.empty:
            st.caption("No se encontró la lista de alumnos de AUDIO.")
        else:
            evento = st.altair_chart(
                _grafico_salon(tabla, elegido), width="stretch",
                on_select="rerun", selection_mode="alumno", key="grafico_salon"
            )
            marcados = (evento or {}).get("selection", {}).get("alumno") or []
            if marcados and marcados[0].get("id") and marcados[0]["id"] != st.session_state.get(clave):
                st.session_state[clave] = marcados[0]["id"]
                st.rerun(scope="fragment")

            jalan = int((tabla["riesgo"] >= LIMITE_JALAR).sum())
            k1, k2, k3 = st.columns(3)
            k1.metric("Alumnos", len(tabla))
            k2.metric("Tendencia a jalar", jalan)
            k3.metric("Van aprobando", len(tabla) - jalan)
            st.caption(
                f"Cada alerta confirmada (celular, audífonos…) sube {RIESGO_POR_ALERTA}%, cada falta "
                f"{RIESGO_POR_FALTA}% y cada asistencia baja {BAJA_POR_ASISTENCIA}%. "
                "Pasa el mouse sobre un punto para ver su detalle."
            )

    if elegido and elegido != alumno_id and not tabla.empty:
        fila = tabla[tabla["id"] == elegido]
        nombre = fila["alumno"].iat[0] if not fila.empty else elegido
    alumno_id = elegido

    with st.container(border=True):

        st.markdown("##### :material/monitoring: Seguimiento del alumno")

        if not alumno_id:
            st.info(
                "Elige **¿Quién es?** en *Revisión del docente* y guarda: aquí aparecerá su "
                "progreso con sus alertas confirmadas y sus faltas.",
                icon=":material/person_search:"
            )
            return

        confirmadas, falsas, fechas_alertas = _alertas(alumno_id, predicciones)
        faltas, asistencias, fechas_faltas = _asistencia(alumno_id)
        eventos = fechas_alertas + fechas_faltas
        pasos = _recorrer(eventos)
        riesgo = pasos[-1][1] if pasos else 0
        jala = riesgo >= LIMITE_JALAR

        c1, c2 = st.columns([2.3, 1], vertical_alignment="center")

        with c1:
            st.altair_chart(_grafico_riesgo(eventos, nombre or alumno_id), width="stretch")

        with c2:
            color = "#F87171" if jala else "#2DD4BF"
            st.markdown(f"""
<div style='text-align:center;padding:.6rem;border-radius:14px;border:1px solid {color};background:#131C2E'>
  <div style='font-size:3rem;line-height:1'>{"😢" if jala else "😊"}</div>
  <div style='color:#E2E8F0;font-weight:700;margin-top:.3rem'>{nombre or alumno_id}</div>
  <div style='color:{color};font-size:2.4rem;font-weight:800'>{riesgo}%</div>
  <div style='color:{color};font-weight:700'>{"Tendencia a jalar" if jala else "Va aprobando"}</div>
</div>""", unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Alertas", confirmadas, help="Uso de celular u objeto confirmado por el docente")
            m2.metric("Faltas", faltas)
            m3, m4 = st.columns(2)
            m3.metric("Falsas", falsas)
            m4.metric("Asistió", asistencias)

        st.caption(
            f":material/info: Cada alerta confirmada sube el riesgo {RIESGO_POR_ALERTA}%, cada falta "
            f"{RIESGO_POR_FALTA}% y cada asistencia lo baja {BAJA_POR_ASISTENCIA}%. Desde {LIMITE_JALAR}% (línea punteada) tiene tendencia a jalar. "
            "Es una guía para el docente, no la nota real."
        )
