"""
config.py — Configuración centralizada del proyecto AEGIS.
Modifica aquí los hiperparámetros sin tocar el código de entrenamiento.
"""
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Config:
    # ── Rutas ────────────────────────────────────────────────────────────
    DIR_DATOS     : Path  = Path("datos")
    DIR_MODELOS   : Path  = Path("modelos")
    DIR_TOKENIZER : Path  = Path("tokenizador")
    ARCHIVO_DATOS : str   = "datos.json"

    # ── Tokenizador (texto) ──────────────────────────────────────────────
    MAX_VOCAB     : int   = 8_000
    MAX_LEN       : int   = 64

    # ── Modelo de texto (BiLSTM) ─────────────────────────────────────────
    EMB_DIM       : int   = 64
    HIDDEN_DIM    : int   = 128
    NUM_LAYERS    : int   = 2
    DROPOUT       : float = 0.3

    # ── Entrenamiento general ────────────────────────────────────────────
    BATCH_SIZE    : int   = 32
    EPOCHS        : int   = 30
    LR            : float = 1e-3
    WEIGHT_DECAY  : float = 1e-4
    GRAD_CLIP     : float = 1.0
    PACIENCIA     : int   = 7

    # ── Evaluación ───────────────────────────────────────────────────────
    F1_MINIMO     : float = 0.80
    UMBRAL_ALERTA : float = 0.80

    # ── Audio ────────────────────────────────────────────────────────────
    AUDIO_SR         : int   = 22050
    AUDIO_DURACION   : float = 2.0
    AUDIO_N_MFCC     : int   = 40
    AUDIO_N_FFT      : int   = 2048
    AUDIO_HOP_LENGTH : int   = 512
    AUDIO_UMBRAL     : float = 0.80

    # ── Video (RLCNN) ────────────────────────────────────────────────────
    VIDEO_ANCHO       : int   = 224
    VIDEO_ALTO        : int   = 224
    VIDEO_N_FRAMES    : int   = 8
    VIDEO_FPS_SAMPLE  : int   = 4
    VIDEO_FEATURE_DIM : int   = 128
    VIDEO_HIDDEN_DIM  : int   = 64
    VIDEO_N_CLASES    : int   = 5
    VIDEO_DROPOUT     : float = 0.3
    VIDEO_UMBRAL      : float = 0.70

    def __post_init__(self):
        self.DIR_DATOS     = Path(self.DIR_DATOS)
        self.DIR_MODELOS   = Path(self.DIR_MODELOS)
        self.DIR_TOKENIZER = Path(self.DIR_TOKENIZER)

    @property
    def ruta_datos(self) -> Path:
        return self.DIR_DATOS / self.ARCHIVO_DATOS
