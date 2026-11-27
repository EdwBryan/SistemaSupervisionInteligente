"""Bus de eventos local (sección 9 de contexto_sistema_asistencia.md): un
WebSocket de pub/sub en el que el módulo de audio publica `audio.llamado` y
`audio.asistencia`, y el grupo de video publica `video.*`. Ningún evento de
video afecta la asistencia; el bus solo los reenvía."""
