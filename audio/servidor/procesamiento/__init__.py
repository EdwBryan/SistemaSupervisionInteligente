"""Procesamiento en vivo: segmentación de voz, fusión de canales, decisión
(reutilizando el modelo de modelo_asistencia) y estado de la asistencia.

Ver sección 8.4 de docs/contexto_sistema_asistencia.md.
"""

import sys
from pathlib import Path

_RAIZ_MODELO = Path(__file__).resolve().parents[2] / "modelo_asistencia"
if str(_RAIZ_MODELO) not in sys.path:
    sys.path.insert(0, str(_RAIZ_MODELO))
