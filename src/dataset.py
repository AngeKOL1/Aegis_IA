"""dataset.py — Dataset PyTorch para mensajes de texto."""
import torch
from torch.utils.data import Dataset
from collections import Counter
from .tokenizador import Tokenizador


class DatasetFraude(Dataset):
    def __init__(self, datos: list, tokenizador: Tokenizador, max_len: int = 64):
        self.tokenizador = tokenizador
        self.max_len     = max_len
        self.textos      = [str(t) for t, _ in datos]
        self.etiquetas   = [int(e) for _, e in datos]

    def __len__(self): return len(self.textos)

    def __getitem__(self, idx):
        ids = self.tokenizador.encode(self.textos[idx], self.max_len)
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(self.etiquetas[idx], dtype=torch.long))

    def resumen(self) -> dict:
        c = Counter(self.etiquetas)
        total = len(self.etiquetas)
        return {'total': total, 'fraude': c[1], 'legítimo': c[0],
                '% fraude': f"{100*c[1]/max(1,total):.1f}%"}

    def peso_clases(self) -> torch.Tensor:
        c = Counter(self.etiquetas)
        n0, n1 = c[0], c[1]
        if n0 == 0 or n1 == 0:
            return torch.tensor([1.0, 1.0])
        return torch.tensor([1.0, n0 / n1], dtype=torch.float)
