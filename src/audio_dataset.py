"""audio_dataset.py — Dataset para clips de audio peligro/normal."""
import torch, numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from collections import Counter
from .audio_preprocesador import AudioPreprocesador


class DatasetAudioPeligro(Dataset):
    CLASES = {'normal': 0, 'peligro': 1}

    def __init__(self, dir_audio, preprocesador=None, augment=False):
        self.prep    = preprocesador or AudioPreprocesador()
        self.augment = augment
        self.muestras = []
        for clase, etiqueta in self.CLASES.items():
            carpeta = Path(dir_audio) / clase
            if not carpeta.exists(): continue
            for ext in ['*.wav', '*.mp3', '*.ogg']:
                for f in carpeta.glob(ext):
                    self.muestras.append((f, etiqueta))
        if not self.muestras:
            raise ValueError(f"No hay archivos de audio en {dir_audio}")

    def __len__(self): return len(self.muestras)

    def __getitem__(self, idx):
        ruta, etiqueta = self.muestras[idx]
        try:
            mfcc = self.prep.procesar_archivo(ruta)
            if self.augment and np.random.random() < 0.5:
                mfcc = mfcc + np.random.normal(0, 0.01, mfcc.shape).astype(np.float32)
            return torch.tensor(mfcc).unsqueeze(0), torch.tensor(etiqueta, dtype=torch.long)
        except Exception:
            vacio = np.zeros((self.prep.n_mfcc, self.prep.n_frames), dtype=np.float32)
            return torch.tensor(vacio).unsqueeze(0), torch.tensor(etiqueta, dtype=torch.long)

    def resumen(self):
        c = Counter(e for _, e in self.muestras)
        return {'total': len(self.muestras), 'peligro': c[1], 'normal': c[0]}

    def peso_clases(self):
        c = Counter(e for _, e in self.muestras)
        n0, n1 = c[0], c[1]
        if n0 == 0 or n1 == 0: return torch.tensor([1.0, 1.0])
        return torch.tensor([1.0, n0 / n1], dtype=torch.float)
