"""video_preprocesador.py — Extrae y normaliza frames de video para el RLCNN."""
import numpy as np
from pathlib import Path
from collections import deque

MEDIA_IMG = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_IMG   = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class VideoPreprocesador:
    def __init__(self, ancho=224, alto=224, n_frames=8, fps_muestra=4):
        self.ancho, self.alto = ancho, alto
        self.n_frames, self.fps_muestra = n_frames, fps_muestra

    def preprocesar_frame(self, frame: np.ndarray) -> np.ndarray:
        import cv2
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (self.ancho, self.alto))
        frame = frame.astype(np.float32) / 255.0
        frame = (frame - MEDIA_IMG) / STD_IMG
        return frame.transpose(2, 0, 1).astype(np.float32)

    def extraer_frames(self, ruta) -> np.ndarray:
        import cv2
        cap   = cv2.VideoCapture(str(ruta))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total == 0: raise ValueError(f"Video vacío: {ruta}")
        indices = np.linspace(0, total - 1, self.n_frames, dtype=int)
        frames  = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            frames.append(self.preprocesar_frame(frame) if ok
                          else (frames[-1] if frames else np.zeros((3, self.alto, self.ancho), dtype=np.float32)))
        cap.release()
        while len(frames) < self.n_frames:
            frames.append(frames[-1])
        return np.stack(frames[:self.n_frames])

    def flujo_camara(self, fuente=0):
        import cv2
        cap    = cv2.VideoCapture(fuente)
        buffer = deque(maxlen=self.n_frames)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir: {fuente}")
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok: break
                buffer.append(self.preprocesar_frame(frame))
                if len(buffer) == self.n_frames:
                    yield np.stack(list(buffer)), frame
        finally:
            cap.release()

    def __repr__(self):
        return f"VideoPreprocesador({self.ancho}×{self.alto}px, {self.n_frames} frames)"
