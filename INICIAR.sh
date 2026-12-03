#!/usr/bin/env bash
# ============================================================
# Sistema de Supervision Inteligente - arranque en Linux/macOS
# (el mismo de INICIAR.bat en Windows)
#  1. La primera vez instala el entorno (.venv).
#  2. Cierra restos de un inicio anterior (puertos 8501/8502/8443).
#  3. Abre la pagina (VIDEO + IMAGEN + PREDICCION + AUDIO), la camara
#     y el microfono de esta laptop. Si cloudflared esta instalado,
#     tambien un link publico.
# Uso:  ./INICIAR.sh            (con link publico si hay cloudflared)
#       ./INICIAR.sh --local    (solo esta laptop y la misma wifi)
# Ctrl+C para terminar.
# ============================================================
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    echo "Preparando el entorno por primera vez (puede tardar varios minutos)..."
    python3.12 -m venv .venv 2>/dev/null || python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requisitos.txt \
        -r audio/servidor/requirements.txt -r audio/modelo_asistencia/requirements.txt
fi

echo "Cerrando restos de un inicio anterior..."
for puerto in 8501 8502 8443; do
    fuser -k "$puerto/tcp" >/dev/null 2>&1 || true
done
rm -f resultados/tunel.json

exec .venv/bin/python integracion/publicar.py "$@"
