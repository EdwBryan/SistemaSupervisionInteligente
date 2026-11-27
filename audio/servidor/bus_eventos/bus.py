"""Bus de eventos: WebSocket local donde el módulo de audio y el grupo de
video publican y reciben eventos (sección 9 de contexto_sistema_asistencia.md).

No hay una regla de decisión aquí — es solo transporte. Quien quiera publicar
o escuchar se conecta a `ws://.../bus` y manda o recibe líneas JSON con los
campos `tipo`, `fuente` y `t` (hora del sistema en milisegundos desde 1970).
Lo que llega de un cliente se reenvía a todos los demás clientes conectados
(por ejemplo, un evento `video.*` del grupo de video llega también a quien
esté escuchando del lado de audio, y viceversa)."""

from __future__ import annotations

import json
import time

from fastapi import WebSocket


def construir_evento(tipo: str, fuente: str, **campos) -> dict:
    return {"tipo": tipo, "fuente": fuente, "t": int(time.time() * 1000), **campos}


class BusEventos:
    def __init__(self) -> None:
        self._clientes: set[WebSocket] = set()

    async def conectar(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clientes.add(websocket)

    def desconectar(self, websocket: WebSocket) -> None:
        self._clientes.discard(websocket)

    async def publicar(self, evento: dict, excluir: WebSocket | None = None) -> None:
        """Manda `evento` a todos los clientes conectados salvo `excluir`
        (quien lo acaba de mandar no necesita recibir su propio eco)."""
        texto = json.dumps(evento, ensure_ascii=False)
        muertos = []
        for cliente in self._clientes:
            if cliente is excluir:
                continue
            try:
                await cliente.send_text(texto)
            except Exception:
                muertos.append(cliente)
        for cliente in muertos:
            self._clientes.discard(cliente)
