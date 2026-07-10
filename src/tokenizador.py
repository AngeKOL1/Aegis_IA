"""
tokenizador.py — Tokenizador de palabras entrenado sobre el corpus.
Tokens especiales: PAD(0), UNK(1), URL(2), NUM(3)
"""
import re, json
from pathlib import Path
from collections import Counter


class Tokenizador:
    TOKENS_ESPECIALES = {"PAD": 0, "UNK": 1, "URL": 2, "NUM": 3}

    def __init__(self):
        self.vocab: dict[str, int] = dict(self.TOKENS_ESPECIALES)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _limpiar(self, texto: str) -> str:
        texto = texto.lower()
        texto = re.sub(r'https?://\S+|www\.\S+|bit\.ly/\S+', ' URL ', texto)
        texto = re.sub(r'\b\d{5,}\b', ' NUM ', texto)
        texto = re.sub(r'[^\w\sáéíóúüñÁÉÍÓÚÜÑ]', ' ', texto)
        texto = re.sub(r'\s+', ' ', texto).strip()
        return texto

    def entrenar(self, textos: list[str], max_vocab: int = 8_000) -> None:
        contador = Counter()
        for texto in textos:
            contador.update(self._limpiar(texto).split())
        cupo = max_vocab - len(self.TOKENS_ESPECIALES)
        for palabra, _ in contador.most_common(cupo):
            if palabra not in self.vocab:
                self.vocab[palabra] = len(self.vocab)
        print(f"  Vocabulario: {self.vocab_size:,} tokens")

    def encode(self, texto: str, max_len: int = 64) -> list[int]:
        palabras = self._limpiar(texto).split()
        ids = [self.vocab.get(p, 1) for p in palabras]
        ids = ids[:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

    def guardar(self, ruta: str | Path) -> None:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open('w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        print(f"  Tokenizador guardado → {ruta}")

    @classmethod
    def cargar(cls, ruta: str | Path) -> "Tokenizador":
        tok = cls()
        tok.vocab = json.load(Path(ruta).open(encoding='utf-8'))
        return tok
