"""entrenar_rlcnn.py — Entrena el RLCNN para detección de comportamientos."""
import time, sys
import torch, torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, classification_report
from src.config import Config
from src.video_preprocesador import VideoPreprocesador
from src.rlcnn_modelo import RLCNN
from src.video_dataset import DatasetVideoComportamientos

def main():
    cfg = Config()
    print("\n" + "═"*62 + "\n  ENTRENAMIENTO — RLCNN (Detector de Comportamientos AEGIS)\n" + "═"*62 + "\n")
    dir_video = cfg.DIR_DATOS / "video"
    if not dir_video.exists(): print(f"❌ {dir_video}\n→ python datos/video/crear_datos_video.py"); sys.exit(1)
    prep = VideoPreprocesador(cfg.VIDEO_ANCHO, cfg.VIDEO_ALTO, cfg.VIDEO_N_FRAMES, cfg.VIDEO_FPS_SAMPLE)
    try:
        ds = DatasetVideoComportamientos(dir_video, prep, augment=True)
    except ValueError as e: print(f"❌ {e}"); sys.exit(1)
    print(f"Dataset: {ds.resumen()}")
    n_val = max(1, int(len(ds)*0.2))
    ds_tr, ds_val = random_split(ds, [len(ds)-n_val, n_val], generator=torch.Generator().manual_seed(42))
    loader_tr  = DataLoader(ds_tr,  batch_size=4, shuffle=True,  num_workers=0)
    loader_val = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modelo = RLCNN(cfg.VIDEO_FEATURE_DIM, cfg.VIDEO_HIDDEN_DIM, cfg.VIDEO_N_CLASES, cfg.VIDEO_DROPOUT).to(device)
    print(f"{modelo} | {device}")
    optim = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=3)
    criterio = nn.CrossEntropyLoss(weight=ds.peso_clases().to(device))
    cfg.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    mejor_f1, sin_mejora = 0.0, 0
    print(f"\n  {'Época':>6}  {'Pérdida':>9}  {'F1':>8}  {'Tiempo':>7}\n  {'─'*40}")
    for ep in range(1, cfg.EPOCHS+1):
        t0 = time.time(); modelo.train(); total = 0
        for clips, y in loader_tr:
            clips, y = clips.to(device), y.to(device)
            optim.zero_grad(); loss = criterio(modelo(clips), y)
            loss.backward(); nn.utils.clip_grad_norm_(modelo.parameters(), cfg.GRAD_CLIP)
            optim.step(); total += loss.item()
        modelo.eval(); preds, reales = [], []
        with torch.no_grad():
            for clips, y in loader_val:
                preds  += modelo(clips.to(device)).argmax(1).cpu().tolist()
                reales += y.tolist()
        f1 = f1_score(reales, preds, average='weighted', zero_division=0)
        marca = " ✓" if f1 > mejor_f1 else ""
        print(f"  {ep:>6}  {total/len(loader_tr):>9.4f}  {f1:>8.3f}  {time.time()-t0:>6.1f}s{marca}")
        sched.step(f1)
        if f1 > mejor_f1:
            mejor_f1, sin_mejora = f1, 0
            torch.save({'model_state': modelo.state_dict(), 'feature_dim': cfg.VIDEO_FEATURE_DIM,
                        'hidden_dim': cfg.VIDEO_HIDDEN_DIM, 'n_clases': cfg.VIDEO_N_CLASES,
                        'dropout': cfg.VIDEO_DROPOUT, 'n_frames': cfg.VIDEO_N_FRAMES,
                        'ancho': cfg.VIDEO_ANCHO, 'alto': cfg.VIDEO_ALTO, 'epoch': ep, 'f1': f1},
                       cfg.DIR_MODELOS / "mejor_modelo_rlcnn.pt")
        else:
            sin_mejora += 1
            if sin_mejora >= cfg.PACIENCIA: print(f"\n  ⏹ Early stop época {ep}"); break
    print(f"\n  Mejor F1: {mejor_f1:.4f}")
    if mejor_f1 >= cfg.F1_MINIMO: print(f"  ✅ Listo → python detectar_tiempo_real.py")
    nombres = list(DatasetVideoComportamientos.CLASES.keys())
    print(classification_report(reales, preds, target_names=[n.capitalize() for n in nombres], labels=list(range(5)), digits=3))

if __name__ == '__main__': main()
