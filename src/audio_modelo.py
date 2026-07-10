"""audio_modelo.py — CNN 2D para detección de peligro en audio."""
import torch
import torch.nn as nn


class ModeloAudioPeligro(nn.Module):
    """CNN sobre espectrograma MFCC. Entrada: [B,1,n_mfcc,n_frames] Salida: [B,2]"""
    def __init__(self, n_mfcc=40, n_frames=87, dropout=0.3):
        super().__init__()
        self.bloque1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.1))
        self.bloque2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.2))
        self.bloque3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2))
        h, w = n_mfcc // 8, n_frames // 8
        self.clasificador = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(64 * h * w, 128),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 2))

    def forward(self, x):
        x = self.bloque3(self.bloque2(self.bloque1(x)))
        return self.clasificador(x.flatten(1))

    def predecir_proba(self, x):
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)[:, 1]

    def n_parametros(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
