"""
core/config.py — Configuración central del backend.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Servidor
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS — orígenes permitidos (React dev server)
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",   # Vite (recomendado)
        "http://localhost:3000",   # Create React App
        "http://localhost:4173",   # Vite preview
        "*",                       # Durante desarrollo
    ]

    # Modelo RLCNN
    UMBRAL_ALERTA: float = 0.70    # Confianza mínima para generar alerta
    N_FRAMES:      int   = 8       # Frames por clip (debe coincidir con entrenamiento)
    ANCHO:         int   = 224
    ALTO:          int   = 224

    # Cámaras disponibles
    # Clave: ID de cámara | Valor: fuente (0 = webcam, ruta = archivo de video)
    CAMARAS: dict[str, str | int] = {
        "cam-01": 0,    # Webcam por defecto
        # "cam-02": 1,  # Segunda webcam (descomentar si existe)
        # "cam-03": "rtsp://usuario:pass@192.168.1.10/stream",  # IP cam
        # "cam-04": "videos/test_cajamarca.mp4",  # Archivo de video
    }

    # Nombres descriptivos de cada cámara
    NOMBRES_CAMARAS: dict[str, str] = {
        "cam-01": "Mercado Central",
        "cam-02": "Jr. Amalia Puga",
        "cam-03": "Plaza de Armas",
        "cam-04": "Av. Hoyos Rubio",
    }

    class Config:
        env_file = ".env"


settings = Settings()
