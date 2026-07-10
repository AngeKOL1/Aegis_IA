"""
rlcnn_modelo.py — RLCNN: CNN espacial + BiLSTM temporal para video.
Entrada:  [B, n_frames, 3, H, W]
Salida:   logits [B, n_clases]
Clases:   0=Normal, 1=Acecho, 2=Manipulación, 3=Arrebato, 4=Huida
"""
import torch
import torch.nn as nn


class ExtractorCNN(nn.Module):
    """Extrae características espaciales de un frame. Entrada: [B,3,224,224]"""
    def __init__(self, feature_dim=128, dropout=0.3):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(3,  16, 3, padding=1), nn.BatchNorm2d(16),  nn.ReLU(), nn.MaxPool2d(2,2))
        self.b2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2,2))
        self.b3 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2,2))
        self.b4 = nn.Sequential(nn.Conv2d(64,128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.proyeccion = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, feature_dim), nn.ReLU())

    def forward(self, x):
        x = self.b4(self.b3(self.b2(self.b1(x))))
        return self.proyeccion(x.flatten(1))


class RLCNN(nn.Module):
    CLASES = {0:'Normal', 1:'Acecho', 2:'Manipulación', 3:'Arrebato', 4:'Huida'}

    def __init__(self, feature_dim=128, hidden_dim=64, n_clases=5, dropout=0.3):
        super().__init__()
        self.cnn = ExtractorCNN(feature_dim, dropout)
        self.lstm = nn.LSTM(feature_dim, hidden_dim, num_layers=2,
                            bidirectional=True, batch_first=True, dropout=dropout)
        self.clasificador = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_dim*2, 64),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, n_clases))

    def forward(self, x):
        B, T, C, H, W = x.shape
        features = self.cnn(x.view(B*T, C, H, W)).view(B, T, -1)
        out, _   = self.lstm(features)
        return self.clasificador(out.mean(dim=1))

    def predecir(self, x):
        with torch.no_grad():
            logits = self.forward(x)
        probas = torch.softmax(logits, dim=-1)[0]
        clase  = probas.argmax().item()
        return clase, probas[clase].item(), {n: probas[i].item() for i, n in self.CLASES.items()}

    def n_parametros(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self):
        return f"RLCNN(CNN:3→16→32→64→128+GAP | BiLSTM 2L | params={self.n_parametros():,})"
