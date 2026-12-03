"""Archivos de salida de cada sesión, en audio/resultados/<fecha_hora>/.

- voces.csv          cada turno de voz con quién habló, qué dijo y qué veía la cámara
- asistencia.csv     la lista del curso con presente/ausente, hora, cómo y foto
- participacion.csv  por persona: intervenciones, segundos hablados, palabras
- alertas_audio.csv  alertas de audio y de audio + video, con su captura
- transcripcion.txt  lo dicho, con hora y hablante

Los CSV van en UTF-8 con BOM para que Excel muestre bien las tildes. asistencia.csv y
participacion.csv se reescriben con cada cambio: siempre están al día, incluso a media sesión.
"""

import csv
from pathlib import Path

import cv2

VOCES = ["hora_inicio", "hora_fin", "duracion_s", "codigo", "hablante", "similitud", "decision", "texto",
         "palabras", "dijo_presente", "personas_en_camara", "caras_en_camara", "boca_que_habla", "origen",
         "objetos_no_permitidos", "alerta", "procesado_s"]
ASISTENCIA = ["codigo", "nombre", "estado", "hora", "como", "similitud", "foto"]
PARTICIPACION = ["codigo", "nombre", "intervenciones", "segundos_hablados", "palabras", "primera", "ultima"]
ALERTAS = ["hora", "tipo", "detalle", "captura"]


def guardar_jpg(ruta, imagen) -> bool:
    """cv2.imwrite falla en Windows si la ruta tiene tildes o ñ: se codifica y se escribe aparte."""
    ok, datos = cv2.imencode(".jpg", imagen)
    if ok:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        Path(ruta).write_bytes(datos.tobytes())
    return ok


class Salida:
    def __init__(self, carpeta: Path, alumnos: list[dict]):
        self.carpeta = carpeta
        (carpeta / "fotos").mkdir(parents=True, exist_ok=True)
        self.alumnos = alumnos
        for nombre, campos in (("voces.csv", VOCES), ("alertas_audio.csv", ALERTAS)):
            with open(carpeta / nombre, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(campos)
        self.escribir_asistencia({})
        self.escribir_participacion({})

    def _agregar(self, nombre, campos, fila: dict):
        with open(self.carpeta / nombre, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, campos, extrasaction="ignore").writerow(fila)

    def voz(self, fila: dict):
        self._agregar("voces.csv", VOCES, fila)
        if fila.get("texto"):
            with open(self.carpeta / "transcripcion.txt", "a", encoding="utf-8") as f:
                f.write(f"[{fila['hora_inicio']}] {fila['hablante']}: {fila['texto']}\n")

    def alerta(self, fila: dict):
        self._agregar("alertas_audio.csv", ALERTAS, fila)

    def _reescribir(self, nombre, campos, filas):
        tmp = self.carpeta / (nombre + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, campos, extrasaction="ignore")
            w.writeheader()
            w.writerows(filas)
        tmp.replace(self.carpeta / nombre)

    def escribir_asistencia(self, presentes: dict):
        """Todos los de la lista (ausentes incluidos) y luego los presentes que no estaban en ella."""
        filas = []
        for a in self.alumnos:
            p = presentes.get(a["codigo"])
            filas.append(p or {"codigo": a["codigo"], "nombre": a["nombre"], "estado": "ausente"})
        lista = {a["codigo"] for a in self.alumnos}
        filas += [p for c, p in presentes.items() if c not in lista]
        self._reescribir("asistencia.csv", ASISTENCIA, filas)

    def escribir_participacion(self, conteo: dict):
        filas = sorted(conteo.values(), key=lambda r: -r["segundos_hablados"])
        self._reescribir("participacion.csv", PARTICIPACION, filas)
