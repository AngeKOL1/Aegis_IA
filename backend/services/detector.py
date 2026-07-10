"""
services/detector.py — Carga el RLCNN y ejecuta inferencia sobre clips de video.

Este servicio es el NÚCLEO del backend: conecta el modelo
entrenado en PyTorch con el pipeline de FastAPI.

El modelo se carga UNA sola vez al iniciar el servidor (en main.py),
y luego se reutiliza para cada frame que llega de las cámaras.
"""
import sys
import torch
import numpy as np
from pathlib import Path

# Importar la arquitectura del modelo desde el proyecto de entrenamiento
# El backend vive en antifraude-ml/backend/, el modelo en antifraude-ml/src/
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.rlcnn_modelo        import RLCNN
from src.video_preprocesador import VideoPreprocesador

# Nombres de las 5 clases — deben coincidir con el entrenamiento
NOMBRES_CLASES = ["normal", "acecho", "manipulacion", "arrebato", "huida"]


class DetectorService:
    """
    Servicio singleton que envuelve el RLCNN entrenado.

    Ciclo de vida:
        1. Al iniciar el servidor → cargar_modelo()
        2. Por cada frame de cámara → analizar_clip(buffer_frames)
        3. Al detener el servidor  → liberar()
    """

    def __init__(self):
        self.modelo: RLCNN | None         = None
        self.prep:   VideoPreprocesador | None = None
        self.modelo_cargado: bool         = False
        self.info_modelo:    dict         = {}

    # ── Carga del modelo ──────────────────────────────────────────────
    def cargar_modelo(self, ruta: str) -> None:
        """
        Carga el checkpoint PyTorch y reconstruye la arquitectura RLCNN.
        Solo se llama una vez al inicio del servidor.
        """
        ck = torch.load(ruta, map_location="cpu", weights_only=False)

        self.modelo = RLCNN(
            feature_dim = ck["feature_dim"],
            hidden_dim  = ck["hidden_dim"],
            n_clases    = ck["n_clases"],
            dropout     = 0.0,   # Sin dropout en inferencia
        )
        self.modelo.load_state_dict(ck["model_state"])
        self.modelo.eval()

        self.prep = VideoPreprocesador(
            ancho    = ck["ancho"],
            alto     = ck["alto"],
            n_frames = ck["n_frames"],
        )

        self.modelo_cargado = True
        self.info_modelo = {
            "epoch":      ck["epoch"],
            "f1":         round(ck["f1"], 4),
            "n_clases":   ck["n_clases"],
            "n_frames":   ck["n_frames"],
            "input_size": f"{ck['alto']}×{ck['ancho']}",
            "parametros": self.modelo.n_parametros(),
        }
        print(f"  Arquitectura: {self.modelo}")
        print(f"  F1 entrenamiento: {ck['f1']:.3f}")

    # ── Inferencia ────────────────────────────────────────────────────
    def analizar_clip(self, buffer_frames: list) -> dict:
        """
        Recibe una lista de N frames preprocesados y devuelve la predicción.

        Args:
            buffer_frames: lista de arrays [3, H, W] (preprocesados por prep)

        Returns:
            {
                "clase_idx":    int,
                "behavior":     str,
                "confidence":   float,
                "probabilities": { nombre: float, ... }
            }

        IMPORTANTE: Esta función es SÍNCRONA (PyTorch no es async).
        Llamarla desde FastAPI usando asyncio.run_in_executor()
        para no bloquear el event loop.
        """
        if not self.modelo_cargado:
            return self._resultado_sin_modelo()

        # Construir tensor [1, N, 3, H, W]
        clip    = np.stack(list(buffer_frames))   # [N, 3, H, W]
        x       = torch.tensor(clip, dtype=torch.float32).unsqueeze(0)

        clase_idx, confianza, probas_dict = self.modelo.predecir(x)

        return {
            "clase_idx":     clase_idx,
            "behavior":      NOMBRES_CLASES[clase_idx],
            "confidence":    round(float(confianza), 4),
            "probabilities": {k: round(float(v), 4) for k, v in probas_dict.items()},
        }

    def _resultado_sin_modelo(self) -> dict:
        """Resultado vacío cuando el modelo no está cargado."""
        return {
            "clase_idx":     0,
            "behavior":      "normal",
            "confidence":    0.0,
            "probabilities": {n: 0.0 for n in NOMBRES_CLASES},
        }

    def liberar(self):
        """Libera la memoria del modelo al detener el servidor."""
        self.modelo = None
        self.prep   = None
        self.modelo_cargado = False


# Instancia global — importada por los routers y la tarea de cámara
detector_service = DetectorService()
