"""video_dataset.py — Dataset de clips de video por clase de comportamiento."""
import torch, numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from collections import Counter
from .video_preprocesador import VideoPreprocesador


class DatasetVideoComportamientos(Dataset):
    CLASES = {'normal':0,'acecho':1,'manipulacion':2,'arrebato':3,'huida':4}
    EXTENSIONES = ['*.avi','*.mp4','*.mov','*.mkv']

    def __init__(self, dir_video, preprocesador=None, augment=False):
        self.prep    = preprocesador or VideoPreprocesador()
        self.augment = augment
        self.muestras = []
        for clase, etiqueta in self.CLASES.items():
            carpeta = Path(dir_video) / clase
            if not carpeta.exists(): continue
            for ext in self.EXTENSIONES:
                for f in sorted(carpeta.glob(ext)):
                    self.muestras.append((f, etiqueta))
        if not self.muestras:
            raise ValueError(f"No hay videos en {dir_video}. Ejecuta: python datos/video/crear_datos_video.py")

    def __len__(self): return len(self.muestras)

    def __getitem__(self, idx):
        ruta, etiqueta = self.muestras[idx]
        try:
            frames = self.prep.extraer_frames(ruta)
            if self.augment and np.random.random() < 0.5:
                frames = frames[:, :, :, ::-1].copy()
            return torch.tensor(frames, dtype=torch.float32), torch.tensor(etiqueta, dtype=torch.long)
        except Exception as e:
            print(f"\n  ⚠️  Error: {ruta.name}: {e}")
            vacio = np.zeros((self.prep.n_frames, 3, self.prep.alto, self.prep.ancho), dtype=np.float32)
            return torch.tensor(vacio), torch.tensor(etiqueta, dtype=torch.long)

    def resumen(self):
        c = Counter(e for _, e in self.muestras)
        nombres = {v:k for k,v in self.CLASES.items()}
        return {'total': len(self.muestras), **{nombres[i]: c[i] for i in range(5)}}

    def peso_clases(self):
        c = Counter(e for _, e in self.muestras)
        n = len(self.muestras)
        return torch.tensor([n / max(1, c[i]*5) for i in range(5)], dtype=torch.float32)
