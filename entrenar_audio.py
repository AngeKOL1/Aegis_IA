"""entrenar_audio.py — Entrena la CNN de detección de peligro por audio."""
import time, sys
import torch, torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, classification_report
from src.config import Config
from src.audio_preprocesador import AudioPreprocesador
from src.audio_modelo import ModeloAudioPeligro
from src.audio_dataset import DatasetAudioPeligro

def main():
    cfg = Config()
    print("\n" + "═"*60 + "\n  ENTRENAMIENTO — Detector de Peligro por Audio\n" + "═"*60 + "\n")
    dir_audio = cfg.DIR_DATOS / "audio"
    if not dir_audio.exists(): print(f"❌ {dir_audio}\n→ python datos/audio/crear_datos_audio.py"); sys.exit(1)
    prep = AudioPreprocesador(cfg.AUDIO_SR, cfg.AUDIO_DURACION, cfg.AUDIO_N_MFCC, cfg.AUDIO_N_FFT, cfg.AUDIO_HOP_LENGTH)
    try:
        ds = DatasetAudioPeligro(dir_audio, prep, augment=True)
    except ValueError as e: print(f"❌ {e}"); sys.exit(1)
    print(f"Dataset: {ds.resumen()}")
    n_val = max(1, int(len(ds)*0.2))
    ds_train, ds_val = random_split(ds, [len(ds)-n_val, n_val], generator=torch.Generator().manual_seed(42))
    loader_tr = DataLoader(ds_train, batch_size=16, shuffle=True)
    loader_val = DataLoader(ds_val, batch_size=16)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modelo = ModeloAudioPeligro(prep.n_mfcc, prep.n_frames).to(device)
    print(f"Modelo: {modelo.n_parametros():,} parámetros | {device}")
    optim = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=3)
    criterio = nn.CrossEntropyLoss(weight=ds.peso_clases().to(device))
    cfg.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    mejor_f1, sin_mejora = 0.0, 0
    print(f"\n  {'Época':>6}  {'Pérdida':>9}  {'F1':>8}  {'Tiempo':>7}\n  {'─'*38}")
    for ep in range(1, 31):
        t0 = time.time(); modelo.train(); total = 0
        for x, y in loader_tr:
            x, y = x.to(device), y.to(device)
            optim.zero_grad(); loss = criterio(modelo(x), y)
            loss.backward(); optim.step(); total += loss.item()
        modelo.eval(); preds, reales = [], []
        with torch.no_grad():
            for x, y in loader_val:
                preds  += modelo(x.to(device)).argmax(1).cpu().tolist()
                reales += y.tolist()
        f1 = f1_score(reales, preds, average='binary', zero_division=0)
        marca = " ✓" if f1 > mejor_f1 else ""
        print(f"  {ep:>6}  {total/len(loader_tr):>9.4f}  {f1:>8.3f}  {time.time()-t0:>6.1f}s{marca}")
        sched.step(f1)
        if f1 > mejor_f1:
            mejor_f1, sin_mejora = f1, 0
            torch.save({'model_state': modelo.state_dict(), 'n_mfcc': prep.n_mfcc,
                        'n_frames': prep.n_frames, 'sr': prep.sr, 'duracion': prep.duracion,
                        'epoch': ep, 'f1': f1}, cfg.DIR_MODELOS / "mejor_modelo_audio.pt")
        else:
            sin_mejora += 1
            if sin_mejora >= cfg.PACIENCIA: print(f"\n  ⏹ Early stop época {ep}"); break
    print(f"\n  Mejor F1: {mejor_f1:.4f}")
    if mejor_f1 >= cfg.F1_MINIMO: print(f"  ✅ Listo → python evaluar_audio.py")
    else: print(f"  ⚠️  Necesitas más grabaciones reales")
    print(classification_report(reales, preds, target_names=['Normal','Peligro'], digits=3))

if __name__ == '__main__': main()
