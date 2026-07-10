"""crear_datos_audio.py — Genera clips de audio sintéticos y muestra instrucciones."""
import numpy as np, soundfile as sf
from pathlib import Path

def main():
    for carpeta in ["datos/audio/peligro", "datos/audio/normal"]:
        Path(carpeta).mkdir(parents=True, exist_ok=True)
    SR, N = 22050, 44100
    t = np.linspace(0, 2.0, N)
    for i in range(1, 16):
        # Peligro: frecuencias altas + ruido (simula grito)
        audio = sum(np.sin(2*np.pi*f*t) for f in [600,900,1200]) + 0.5*np.random.randn(N)
        audio = (audio / np.abs(audio).max() * 0.9).astype(np.float32)
        sf.write(f"datos/audio/peligro/sintetico_{i:02d}.wav", audio, SR)
        # Normal: frecuencias bajas + poco ruido
        audio = sum(0.3*np.sin(2*np.pi*f*t) for f in [150,250]) + 0.05*np.random.randn(N)
        audio = (audio / max(np.abs(audio).max(), 1e-6) * 0.3).astype(np.float32)
        sf.write(f"datos/audio/normal/sintetico_{i:02d}.wav", audio, SR)
    print("✓ 15 clips sintéticos por clase creados en datos/audio/")
    print("IMPORTANTE: Reemplázalos con grabaciones reales para un modelo útil.")
    print("Ver instrucciones completas en datos/audio/INSTRUCCIONES.md")
    print("→ python entrenar_audio.py")

if __name__ == "__main__": main()
