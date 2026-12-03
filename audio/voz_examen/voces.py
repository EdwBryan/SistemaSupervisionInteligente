"""Quién habla: huella de voz ECAPA y comparación con las huellas guardadas y las de la sesión.

Las huellas guardadas (opcionales) vienen del registro de voz de aula-voz. Sin ellas, las voces
se distinguen igual dentro de la sesión: quien da asistencia queda como referencia, y las demás
voces se agrupan como «Voz 1», «Voz 2»…

`quien` solo compara (no cambia nada); el supervisor decide a quién se atribuye el turno y
recién entonces lo suma con `sumar`. Así un turno mal atribuido no ensucia la voz de nadie.
"""

import json
import logging
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .config import HUELLAS, MARGEN_LIBRE, MISMA_VOZ, MODELOS, UMBRAL_HUELLA, UMBRAL_LLAMADO

warnings.filterwarnings("ignore", module="speechbrain")
logging.getLogger("speechbrain").setLevel(logging.WARNING)


@lru_cache(maxsize=1)
def ecapa():
    """ECAPA (SpeechBrain). La primera vez lo descarga en modelos/ecapa (necesita internet)."""
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    carpeta = MODELOS / "ecapa"
    origen = str(carpeta) if (carpeta / "hyperparams.yaml").exists() else "speechbrain/spkrec-ecapa-voxceleb"
    return EncoderClassifier.from_hparams(source=origen, savedir=str(carpeta), run_opts={"device": "cpu"},
                                          local_strategy=LocalStrategy.COPY)


def huella(x: np.ndarray) -> np.ndarray:
    """Vector de 192 números que resume la voz, con norma 1. x: float32 a 16 kHz."""
    import torch
    with torch.no_grad():
        v = ecapa().encode_batch(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0))
    v = v.squeeze().cpu().numpy()
    return v / np.linalg.norm(v)


def anonima(codigo: str | None) -> bool:
    return (codigo or "").startswith("voz_")


@dataclass
class Persona:
    codigo: str
    nombre: str
    v: np.ndarray       # suma de huellas de la sesión (se normaliza al comparar)
    n: int = 1

    @property
    def media(self) -> np.ndarray:
        return self.v / np.linalg.norm(self.v)


@dataclass
class Voces:
    codigos: list = field(default_factory=list)     # huellas guardadas
    nombres: list = field(default_factory=list)
    matriz: np.ndarray | None = None
    sesion: dict = field(default_factory=dict)      # codigo → Persona (oídas en esta sesión)
    anonimas: int = 0

    @classmethod
    def cargar(cls) -> "Voces":
        try:
            info = json.loads((HUELLAS / "alumnos.json").read_text(encoding="utf-8"))
            m = np.load(HUELLAS / "huellas.npz")["matriz"]
            return cls([a["codigo"] for a in info["alumnos"]], [a["nombre"] for a in info["alumnos"]],
                       m / np.linalg.norm(m, axis=1, keepdims=True))
        except FileNotFoundError:
            return cls()

    # ---------- comparar (no cambia nada) ----------
    def libre(self, v: np.ndarray) -> tuple[str | None, float]:
        """Alumno de las huellas guardadas sin pista del nombre: umbral y margen sobre el segundo."""
        if self.matriz is None or not len(self.codigos):
            return None, 0.0
        sims = self.matriz @ v
        orden = np.argsort(sims)[::-1]
        mejor = float(sims[orden[0]])
        segundo = float(sims[orden[1]]) if len(orden) > 1 else -1.0
        if mejor >= UMBRAL_HUELLA and mejor - segundo >= MARGEN_LIBRE:
            return self.codigos[int(orden[0])], mejor
        return None, mejor

    def confirma(self, v: np.ndarray, codigo: str) -> float | None:
        """Similitud con la huella guardada de `codigo` (None si no tiene huella)."""
        if self.matriz is None or codigo not in self.codigos:
            return None
        return float(self.matriz[self.codigos.index(codigo)] @ v)

    def llamado_ok(self, v: np.ndarray, codigo: str) -> bool:
        """Dijo ser `codigo`: basta UMBRAL_LLAMADO si nadie de fuera se parece claramente más
        (igual que en aula-voz)."""
        s = self.confirma(v, codigo)
        if s is None:
            return False
        return s >= UMBRAL_LLAMADO and float((self.matriz @ v).max()) - s < MARGEN_LIBRE

    def de_sesion(self, v: np.ndarray, solo=None) -> tuple[str | None, float]:
        """La persona de la sesión más parecida (entre `solo`, si se da) y su similitud."""
        cand = [(c, p) for c, p in self.sesion.items() if solo is None or c in solo]
        if not cand:
            return None, 0.0
        cod, p = max(cand, key=lambda kv: float(kv[1].media @ v))
        return cod, float(p.media @ v)

    def quien(self, v: np.ndarray) -> dict:
        """Quién habla, sin pista del nombre: huella guardada, persona ya oída o voz nueva
        (codigo None)."""
        cod, sim = self.libre(v)
        if cod:
            return {"codigo": cod, "nombre": self.nombre(cod), "similitud": round(sim, 3), "decision": "huella"}
        cod, sim = self.de_sesion(v)
        # Con alguien que ya dijo su nombre basta el umbral de huella medido en aula-voz; para
        # juntar dos voces anónimas se pide más (MISMA_VOZ).
        if cod and sim >= (MISMA_VOZ if anonima(cod) else UMBRAL_HUELLA):
            return {"codigo": cod, "nombre": self.nombre(cod), "similitud": round(sim, 3), "decision": "sesion"}
        return {"codigo": None, "nombre": "", "similitud": round(sim, 3), "decision": "nueva"}

    def nombre(self, codigo: str) -> str:
        if codigo in self.sesion:
            return self.sesion[codigo].nombre
        return self.nombres[self.codigos.index(codigo)] if codigo in self.codigos else codigo

    # ---------- cambiar ----------
    def nueva_anonima(self) -> tuple[str, str]:
        self.anonimas += 1
        return f"voz_{self.anonimas}", f"Voz {self.anonimas}"

    def sumar(self, codigo: str, nombre: str, v: np.ndarray):
        if codigo in self.sesion:
            p = self.sesion[codigo]
            p.v, p.n = p.v + v, p.n + 1
        else:
            self.sesion[codigo] = Persona(codigo, nombre, v.copy())

    def renombrar(self, viejo: str, codigo: str, nombre: str):
        """Una voz anónima resultó ser un alumno (dijo su nombre): se juntan."""
        p = self.sesion.pop(viejo, None)
        if p is None:
            return
        if codigo in self.sesion:
            self.sesion[codigo].v += p.v
            self.sesion[codigo].n += p.n
        else:
            self.sesion[codigo] = Persona(codigo, nombre, p.v, p.n)
