"""Abre el micrófono de la laptop con sounddevice y lo entrega como un canal
más, con el mismo formato (16 kHz, mono) y las mismas reglas que los
celulares (sección 8.3 de contexto_sistema_asistencia.md)."""

from __future__ import annotations

from .gestor_canales import Canal, GestorCanales

try:
    import sounddevice as sd
except OSError as error:  # PortAudio no instalado o sin dispositivo
    sd = None
    _ERROR_IMPORTACION = error
else:
    _ERROR_IMPORTACION = None


class CapturaMicrofonoLaptop:
    def __init__(self, gestor_canales: GestorCanales, nombre_canal: str = "laptop", bloque_s: float = 0.03):
        if sd is None:
            raise RuntimeError(f"No se pudo cargar sounddevice/PortAudio: {_ERROR_IMPORTACION}")
        self.gestor_canales = gestor_canales
        self.nombre_canal = nombre_canal
        dispositivo_info = sd.query_devices(kind="input")
        self.frecuencia_hz = int(dispositivo_info["default_samplerate"])
        self.bloque_muestras = max(1, int(bloque_s * self.frecuencia_hz))
        self.canal: Canal = gestor_canales.registrar(nombre_canal, self.frecuencia_hz)
        self._stream = sd.InputStream(
            samplerate=self.frecuencia_hz,
            channels=1,
            dtype="float32",
            blocksize=self.bloque_muestras,
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status):  # noqa: ANN001 - firma la fija sounddevice
        self.canal.agregar(indata[:, 0].copy())

    def iniciar(self) -> None:
        self._stream.start()

    def detener(self) -> None:
        self._stream.stop()
        self._stream.close()
        self.gestor_canales.quitar(self.nombre_canal)


def dispositivo_entrada_disponible() -> bool:
    if sd is None:
        return False
    try:
        sd.query_devices(kind="input")
        return True
    except Exception:
        return False
