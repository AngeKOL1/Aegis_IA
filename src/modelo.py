"""
modelo.py — Clasificador BiLSTM para detección de fraude en mensajes.
Entrada:  [batch, seq_len] IDs de tokens
Salida:   logits [batch, 2]  → legítimo | fraude
"""
import torch
import torch.nn as nn


class ModeloFraude(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 64,
                 hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers,
                            bidirectional=True, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.clasificador = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        mascara = (x != 0).float().unsqueeze(-1)
        pooled  = (out * mascara).sum(1) / mascara.sum(1).clamp(min=1)
        return self.clasificador(pooled)

    def predecir_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
        return torch.softmax(logits, dim=-1)[:, 1]

    def n_parametros(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
