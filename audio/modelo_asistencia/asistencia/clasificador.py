"""Entrenamiento, calibración y regla de decisión. Una sola regla para todo
el proyecto (sección 9 de modelo_asistencia_voz.md)."""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

CLASE_DESCONOCIDO = "__desconocido__"


def crear_clasificador(tipo: str = "logreg") -> Pipeline:
    if tipo == "logreg":
        modelo = LogisticRegression(max_iter=2000)
    elif tipo == "svm":
        modelo = SVC(probability=True, kernel="rbf")
    elif tipo == "mlp":
        modelo = MLPClassifier(hidden_layer_sizes=(128,), max_iter=2000)
    else:
        raise ValueError(f"Tipo de clasificador desconocido: '{tipo}' (usa logreg, svm o mlp)")
    return Pipeline(
        [
            ("escalado", StandardScaler()),
            ("normalizado", Normalizer(norm="l2")),
            ("clasificador", modelo),
        ]
    )


def calcular_centroides(vectores: np.ndarray, etiquetas: np.ndarray) -> dict[str, np.ndarray]:
    centroides = {}
    for clase in np.unique(etiquetas):
        promedio = vectores[etiquetas == clase].mean(axis=0)
        norma = np.linalg.norm(promedio)
        centroides[str(clase)] = promedio / norma if norma > 1e-9 else promedio
    return centroides


@dataclass
class ModeloAsistencia:
    clases: list[str]
    pipeline: Pipeline
    centroides: dict[str, np.ndarray]
    umbral_similitud: float = 0.0
    umbral_alto: float = 0.9
    umbral_bajo: float = 0.3
    margen_candidatos: float = 0.15
    backend_embeddings: str = "ecapa"
    config_audio: dict = field(default_factory=dict)

    def guardar(self, ruta) -> None:
        joblib.dump(self, ruta)

    @staticmethod
    def cargar(ruta) -> "ModeloAsistencia":
        return joblib.load(ruta)

    def probabilidades(self, vector: np.ndarray) -> dict[str, float]:
        probas = self.pipeline.predict_proba(vector.reshape(1, -1))[0]
        return dict(zip(self.pipeline.classes_, probas))

    def similitud_centroide(self, vector: np.ndarray, clase: str) -> float:
        centroide = self.centroides.get(clase)
        if centroide is None:
            return 0.0
        a = vector / (np.linalg.norm(vector) + 1e-9)
        b = centroide / (np.linalg.norm(centroide) + 1e-9)
        return float(np.dot(a, b))

    def mejores_clases(self, vector: np.ndarray, n: int = 3) -> list[tuple[str, float]]:
        probas = self.probabilidades(vector)
        return sorted(probas.items(), key=lambda kv: kv[1], reverse=True)[:n]

    def decidir(self, vector: np.ndarray, candidatos: list[str] | None = None) -> dict:
        probas = self.probabilidades(vector)
        mejor_global_clase, mejor_global_p = max(probas.items(), key=lambda kv: kv[1])

        if not candidatos:
            if mejor_global_clase == CLASE_DESCONOCIDO:
                return self._resultado("desconocido", None, mejor_global_p, 0.0)
            similitud = self.similitud_centroide(vector, mejor_global_clase)
            if mejor_global_p >= self.umbral_alto and similitud >= self.umbral_similitud:
                return self._resultado("presente", mejor_global_clase, mejor_global_p, similitud)
            if mejor_global_p >= self.umbral_bajo:
                return self._resultado("repetir", None, mejor_global_p, similitud)
            return self._resultado("desconocido", None, mejor_global_p, similitud)

        candidatos_validos = [c for c in candidatos if c in self.centroides and c != CLASE_DESCONOCIDO]
        if not candidatos_validos:
            return self._resultado("sin_huella", None, 0.0, 0.0)

        if mejor_global_clase not in candidatos_validos and mejor_global_clase != CLASE_DESCONOCIDO:
            similitud_global = self.similitud_centroide(vector, mejor_global_clase)
            if mejor_global_p >= self.umbral_alto and similitud_global >= self.umbral_similitud:
                return self._resultado("otro_estudiante", mejor_global_clase, mejor_global_p, similitud_global)

        # Importante: NO se renormalizan las probabilidades a que sumen 1 entre
        # los candidatos. Con un solo candidato eso lo deja automáticamente en
        # 100% sin importar qué tan segura esté la voz, lo que dejaría pasar
        # una suplantación con solo que la similitud superara el umbral mínimo.
        # Se usan las probabilidades crudas (sobre todas las clases) y, si hay
        # un solo candidato, se compara contra el mejor competidor global.
        subprobas = {c: probas.get(c, 0.0) for c in candidatos_validos}
        ordenados = sorted(subprobas.items(), key=lambda kv: kv[1], reverse=True)
        mejor_clase, mejor_p = ordenados[0]
        if len(ordenados) > 1:
            siguiente_p = ordenados[1][1]
        else:
            ordenados_global = sorted(probas.items(), key=lambda kv: kv[1], reverse=True)
            siguiente_p = next((p for c, p in ordenados_global if c != mejor_clase), 0.0)
        similitud = self.similitud_centroide(vector, mejor_clase)

        if (
            mejor_p >= self.umbral_alto
            and similitud >= self.umbral_similitud
            and (mejor_p - siguiente_p) >= self.margen_candidatos
        ):
            return self._resultado("presente", mejor_clase, mejor_p, similitud)
        if mejor_p >= self.umbral_bajo:
            return self._resultado("repetir", None, mejor_p, similitud)
        return self._resultado("desconocido", None, mejor_p, similitud)

    @staticmethod
    def _resultado(decision: str, estudiante: str | None, confianza: float, similitud: float) -> dict:
        return {
            "decision": decision,
            "estudiante": estudiante,
            "confianza": float(confianza),
            "similitud": float(similitud),
        }


def decidir_lote(
    modelo: ModeloAsistencia,
    vectores: np.ndarray,
    lista_candidatos: list[list[str] | None] | None = None,
) -> list[dict]:
    resultados = []
    for i, vector in enumerate(vectores):
        candidatos = lista_candidatos[i] if lista_candidatos else None
        resultados.append(modelo.decidir(vector, candidatos))
    return resultados


def calibrar_umbrales(
    modelo: ModeloAsistencia,
    vectores_validacion: np.ndarray,
    etiquetas_validacion: np.ndarray,
    falsos_aceptados_max: float = 0.01,
) -> dict:
    """Calibra con audios NO usados para entrenar, sin aumentar (sección 10)."""
    similitudes_propias = [
        modelo.similitud_centroide(vector, etiqueta)
        for vector, etiqueta in zip(vectores_validacion, etiquetas_validacion)
        if etiqueta != CLASE_DESCONOCIDO
    ]
    modelo.umbral_similitud = float(np.percentile(similitudes_propias, 5) - 0.02) if similitudes_propias else 0.0

    mejor_umbral = 0.99
    encontrado = False
    for umbral in np.arange(0.30, 0.991, 0.01):
        modelo.umbral_alto = float(umbral)
        falsos = 0
        for vector, etiqueta in zip(vectores_validacion, etiquetas_validacion):
            resultado = modelo.decidir(vector)
            if resultado["decision"] in ("presente", "otro_estudiante"):
                esperado = None if etiqueta == CLASE_DESCONOCIDO else etiqueta
                if resultado["estudiante"] != esperado:
                    falsos += 1
        tasa_falsos = falsos / len(vectores_validacion) if len(vectores_validacion) else 0.0
        if tasa_falsos <= falsos_aceptados_max:
            mejor_umbral = float(umbral)
            encontrado = True
            break
    modelo.umbral_alto = mejor_umbral
    if not encontrado:
        print(
            f"Aviso: ningún umbral entre 0.30 y 0.99 mantuvo los falsos aceptados por debajo de "
            f"{falsos_aceptados_max:.2%}; se usa 0.99."
        )
    modelo.umbral_bajo = max(0.25, mejor_umbral / 2)

    return {
        "umbral_similitud": modelo.umbral_similitud,
        "umbral_alto": modelo.umbral_alto,
        "umbral_bajo": modelo.umbral_bajo,
        "umbral_encontrado_en_rejilla": encontrado,
    }
