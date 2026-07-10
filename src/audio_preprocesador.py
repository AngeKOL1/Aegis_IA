"""audio_preprocesador.py — Extrae MFCCs de clips de audio."""
import numpy as np
import math
from pathlib import Path


class AudioPreprocesador:
    def __init__(self, sr=22050, duracion=2.0, n_mfcc=40, n_fft=2048, hop_length=512):
        self.sr, self.duracion = sr, duracion
        self.n_mfcc, self.n_fft, self.hop_length = n_mfcc, n_fft, hop_length
        self.n_samples = int(sr * duracion)

    @property
    def n_frames(self) -> int:
        return math.ceil(self.n_samples / self.hop_length)

    def _cargar_audio(self, ruta):
        import librosa
        audio, _ = librosa.load(str(ruta), sr=self.sr, duration=self.duracion, mono=True)
        if len(audio) < self.n_samples:
            audio = np.pad(audio, (0, self.n_samples - len(audio)))
        return audio[:self.n_samples]

    def extraer_mfcc(self, audio: np.ndarray) -> np.ndarray:
        import librosa
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=self.n_mfcc,
                                     n_fft=self.n_fft, hop_length=self.hop_length)
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return mfcc.astype(np.float32)

    def procesar_archivo(self, ruta) -> np.ndarray:
        return self.extraer_mfcc(self._cargar_audio(ruta))

    def procesar_array(self, audio: np.ndarray) -> np.ndarray:
        audio = audio.flatten()
        if len(audio) < self.n_samples:
            audio = np.pad(audio, (0, self.n_samples - len(audio)))
        return self.extraer_mfcc(audio[:self.n_samples])
