"""Estado de la asistencia de una sesión: pendiente, presente, repetir o sin
huella por estudiante, más el llamado actual (sección 8.4, pasos 3, 6 y 7, de
contexto_sistema_asistencia.md). El llamado se puede fijar manualmente —
ese es el modo de respaldo que siempre debe existir.

Todo lo que ve el profesor (lista del curso, llamado, estado) usa el `id`
oficial de estudiantes.csv. El modelo de voz, en cambio, conoce a cada
estudiante por el nombre de su carpeta de grabaciones (que puede estar
escrito en otro orden). La traducción entre ambos espacios ocurre solo aquí,
usando el mapa que arma `asistencia.datos.construir_mapa_oficial_a_carpeta`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EventoAsistencia:
    momento_s: float
    estudiante: str | None  # id oficial, no el nombre de la carpeta
    decision: str
    confianza: float
    similitud: float
    canales: list[str]
    llamado: list[str] | None


class EstadoAsistencia:
    def __init__(
        self,
        estudiantes_del_curso: list[str],
        mapa_oficial_a_carpeta: dict[str, str],
        ventana_llamado_s: float = 8.0,
    ):
        self.estudiantes_del_curso = list(estudiantes_del_curso)
        self.mapa_oficial_a_carpeta = dict(mapa_oficial_a_carpeta)
        self.mapa_carpeta_a_oficial = {v: k for k, v in mapa_oficial_a_carpeta.items()}
        self.estudiantes_inscritos = set(mapa_oficial_a_carpeta.keys())
        self.ventana_llamado_s = ventana_llamado_s
        self.estado: dict[str, str] = {
            e: ("pendiente" if e in self.estudiantes_inscritos else "sin_huella") for e in self.estudiantes_del_curso
        }
        self.hora_marca: dict[str, float] = {}
        self.eventos: list[EventoAsistencia] = []
        self._llamado_actual: list[str] | None = None  # ids oficiales
        self._llamado_hasta: float = -1.0

    def fijar_llamado(self, candidatos_oficiales: list[str], momento_s: float) -> None:
        """Fija el llamado actual (manual, o resultado del reconocimiento del
        apellido del profesor cuando exista). `candidatos_oficiales` son ids
        de estudiantes.csv."""
        self._llamado_actual = candidatos_oficiales
        self._llamado_hasta = momento_s + self.ventana_llamado_s

    def marcar_llamado_no_entendido(self) -> None:
        self._llamado_actual = None
        self._llamado_hasta = -1.0

    def llamado_vigente_oficial(self, momento_s: float) -> list[str] | None:
        if self._llamado_actual and momento_s <= self._llamado_hasta:
            return self._llamado_actual
        return None

    def llamado_vigente_carpeta(self, momento_s: float) -> list[str] | None:
        """Mismo llamado, traducido a nombres de carpeta para pasarlo al
        modelo. Un id sin carpeta mapeada se deja tal cual: el modelo lo
        descarta solo (no coincide con ningún centroide), así que el llamado
        completo sigue dando 'sin_huella' en vez de tratarse como libre."""
        llamado = self.llamado_vigente_oficial(momento_s)
        if llamado is None:
            return None
        return [self.mapa_oficial_a_carpeta.get(id_, id_) for id_ in llamado]

    def registrar_evento(self, momento_s: float, resultado: dict, canales: list[str]) -> EventoAsistencia:
        """`resultado` viene de MotorDecision: su 'estudiante' es un nombre
        de carpeta. Se traduce a id oficial antes de guardar el evento."""
        estudiante_carpeta = resultado.get("estudiante")
        estudiante_oficial = self.mapa_carpeta_a_oficial.get(estudiante_carpeta, estudiante_carpeta)
        decision = resultado["decision"]
        llamado = self.llamado_vigente_oficial(momento_s)

        evento = EventoAsistencia(
            momento_s,
            estudiante_oficial,
            decision,
            resultado.get("confianza", 0.0),
            resultado.get("similitud", 0.0),
            canales,
            llamado,
        )
        self.eventos.append(evento)

        if decision in ("presente", "otro_estudiante") and estudiante_oficial:
            self.estado[estudiante_oficial] = "presente"
            self.hora_marca[estudiante_oficial] = momento_s
        elif decision == "repetir" and llamado:
            for id_oficial in llamado:
                if self.estado.get(id_oficial) == "pendiente":
                    self.estado[id_oficial] = "repetir"
        elif decision == "sin_huella" and llamado:
            for id_oficial in llamado:
                if id_oficial in self.estado:
                    self.estado[id_oficial] = "sin_huella"
        return evento

    def confirmar_manual(self, estudiante_oficial: str, momento_s: float, presente: bool = True) -> None:
        """El profesor confirma a mano (obligatorio para quienes no tienen huella)."""
        self.estado[estudiante_oficial] = "presente" if presente else "ausente"
        self.hora_marca[estudiante_oficial] = momento_s

    def cerrar_sesion(self) -> None:
        """Quien nunca recibió marca queda ausente al cerrar."""
        for estudiante, estado in self.estado.items():
            if estado == "pendiente":
                self.estado[estudiante] = "ausente"

    def resumen(self) -> dict:
        conteo: dict[str, int] = {}
        for valor in self.estado.values():
            conteo[valor] = conteo.get(valor, 0) + 1
        return {
            "estado_por_estudiante": dict(self.estado),
            "hora_marca": dict(self.hora_marca),
            "conteo": conteo,
            "total_eventos": len(self.eventos),
        }
