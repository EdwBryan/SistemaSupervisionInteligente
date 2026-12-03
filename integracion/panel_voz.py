# ============================================================
# VOZ EN EL EXAMEN DENTRO DE LA SECCION VIDEO
# El microfono de la laptop se abre junto con la camara
# (camara_video.py -> audio/voz_examen). Aqui se muestra lo que
# oye, cruzado con lo que ve la camara:
#   - debajo de la camara: barra de voz (como la del objeto no
#     permitido) y quien esta hablando
#   - un cuadro "Voz en el examen": asistencia por voz, lo que se
#     dice, participacion y los CSV para descargar
# Las alertas de voz van a la misma lista de alertas de VIDEO y
# siguen el mismo camino hacia IMAGEN y PREDICCION.
#
# Privacidad: los nombres y lo que se dice solo se ven en la laptop
# anfitriona; por el link publico solo se ven los conteos.
# ============================================================

import os

import pandas as pd
import streamlit as st

# Nombre de cada alerta de voz en la lista de alertas de VIDEO
# (el "objeto" que IMAGEN lee del nombre del archivo)
NOMBRES_OBJETO_VOZ = {
    "voz_con_telefono": "Voz + teléfono",
    "voz_con_audifonos": "Voz + audífonos",
    "conversacion": "Conversación",
    "voz_fuera_de_camara": "Voz fuera de cámara",
    "voz_ajena": "Voz ajena",
    "suplantacion": "Suplantación",
}

NOMBRES_ALERTA_VOZ = {
    "voz_con_telefono": "Habla con un teléfono a la vista",
    "voz_con_audifonos": "Habla con audífonos a la vista",
    "conversacion": "Conversación durante el examen",
    "voz_fuera_de_camara": "Voz de alguien fuera de cámara",
    "voz_ajena": "Voz distinta a la de quien dio asistencia",
    "suplantacion": "Posible suplantación de identidad",
}

ICONO_VOZ = ":material/record_voice_over:"


def _estado(sesion):

    audio = getattr(sesion, "audio", None)

    if audio is None or not sesion.activa:
        return None

    return audio.estado()


@st.fragment(run_every=1.0)
def voz_bajo_camara(sesion, anfitrion):
    """
    Barra de voz durante el examen y quien habla, debajo de la camara.
    """

    e = _estado(sesion)

    if e is None:
        st.caption(f"{ICONO_VOZ} El micrófono se abre junto con la cámara.")
        return

    if not e["activo"]:
        st.caption(f"{ICONO_VOZ} {e['mensaje']}")
        return

    if e["voz_s"] is not None:
        st.progress(
            min(e["voz_s"] / e["tiempo_alerta"], 1.0),
            text=f"Voz durante el examen: {e['voz_s']:.1f} s de {e['tiempo_alerta']} s"
        )

    if e["sin_senal"]:
        st.warning("El micrófono no da señal: revisa cuál está elegido (variable AUDIO_MIC).",
                   icon=":material/mic_off:")
    elif not e["listo"]:
        st.caption(f"{ICONO_VOZ} Cargando los modelos de voz…")
    elif e["hablando"]:
        quien = ", ".join(e["quien_habla"]) if anfitrion and e["quien_habla"] else ""
        st.caption(f"🔴 {ICONO_VOZ} Hablando{(': ' + quien) if quien else ''}")
    else:
        st.caption(f"⚪ {ICONO_VOZ} Silencio")


@st.fragment(run_every=2.0)
def panel_voz_examen(sesion, anfitrion):
    """
    Asistencia por voz, lo que se dice y participacion de la sesion.
    """

    t1, t2 = st.columns([3, 2], vertical_alignment="bottom")
    t1.markdown(f"##### {ICONO_VOZ} Voz en el examen")

    e = _estado(sesion)

    if e is None or not e["activo"]:
        st.caption("Se activa al iniciar la cámara: usa el micrófono de esta laptop.")
        return

    if e["avisos"]:
        t2.caption("⚠️ " + "; ".join(e["avisos"]))

    c1, c2, c3 = st.columns([1, 1.4, 1])

    with c1:
        total = f" de {e['total_lista']}" if e["total_lista"] else ""
        st.markdown(f"**Asistencia por voz** · {len(e['presentes'])}{total}")
        st.caption("El alumno dice su nombre y «presente».")

        if anfitrion and e["presentes"]:
            st.dataframe(
                pd.DataFrame([{"Alumno": p["nombre"], "Hora": p["hora"], "Cómo": p["como"]}
                              for p in e["presentes"]]),
                hide_index=True, width="stretch", height=180
            )

    with c2:
        st.markdown("**Lo que se dice**")

        if not anfitrion:
            st.caption("Solo se muestra en la laptop anfitriona.")
        elif not e["subtitulos"]:
            st.caption("Aún no se ha transcrito nada.")
        else:
            for hora, quien, texto in reversed(e["subtitulos"]):
                st.markdown(f"<small>{hora} · <b>{quien}</b></small><br>{texto}",
                            unsafe_allow_html=True)

    with c3:
        st.markdown("**Participación**")

        if e["participacion"]:
            st.dataframe(
                pd.DataFrame([{
                    "Quién": p["nombre"] if anfitrion else f"Persona {i + 1}",
                    "Veces": p["intervenciones"],
                    "Segundos": p["segundos_hablados"]
                } for i, p in enumerate(e["participacion"])]),
                hide_index=True, width="stretch", height=180
            )
        else:
            st.caption("Nadie ha hablado todavía.")

    if anfitrion:
        botones = st.columns(4)

        for boton, (archivo, titulo) in zip(botones, (
            ("voces.csv", "Voces"), ("asistencia.csv", "Asistencia"),
            ("participacion.csv", "Participación"), ("alertas_audio.csv", "Alertas de voz")
        )):
            ruta = os.path.join(e["carpeta"], archivo)

            if os.path.exists(ruta):
                with open(ruta, "rb") as f:
                    boton.download_button(titulo, f.read(), file_name=archivo, mime="text/csv",
                                          icon=":material/download:", width="stretch",
                                          key=f"csv_voz_{archivo}")
