"""entrenar.py — Entrena el BiLSTM detector de fraude en mensajes de texto."""
import json, time, sys
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from src.config import Config
from src.tokenizador import Tokenizador
from src.modelo import ModeloFraude
from src.dataset import DatasetFraude

def main():
    cfg = Config()
    print("\n" + "═"*60)
    print("  ENTRENAMIENTO — Detector de Fraude (Texto)")
    print("═"*60 + "\n")

    if not cfg.ruta_datos.exists():
        print(f"  ❌ No se encontró {cfg.ruta_datos}")
        print(f"  → Ejecuta: python datos/crear_dataset.py")
        sys.exit(1)

    todos = json.load(open(cfg.ruta_datos, encoding='utf-8'))
    fraudes = sum(1 for _,e in todos if int(e)==1)
    print(f"[1/4] Datos: {len(todos)} mensajes (fraude:{fraudes} | legítimo:{len(todos)-fraudes})")

    train_d, val_d = train_test_split(todos, test_size=0.2,
                     stratify=[int(e) for _,e in todos], random_state=42)

    print(f"[2/4] Tokenizador...")
    cfg.DIR_TOKENIZER.mkdir(parents=True, exist_ok=True)
    tok = Tokenizador()
    tok.entrenar([t for t,_ in train_d], cfg.MAX_VOCAB)
    tok.guardar(cfg.DIR_TOKENIZER / "vocab.json")

    ds_train = DatasetFraude(train_d, tok, cfg.MAX_LEN)
    ds_val   = DatasetFraude(val_d,   tok, cfg.MAX_LEN)
    pesos    = ds_train.peso_clases()
    loader_train = DataLoader(ds_train, batch_size=cfg.BATCH_SIZE, shuffle=True)
    loader_val   = DataLoader(ds_val,   batch_size=cfg.BATCH_SIZE)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[3/4] Modelo — dispositivo: {device}")
    modelo = ModeloFraude(tok.vocab_size, cfg.EMB_DIM, cfg.HIDDEN_DIM,
                          cfg.NUM_LAYERS, cfg.DROPOUT).to(device)
    print(f"  Parámetros: {modelo.n_parametros():,}")

    optim    = torch.optim.AdamW(modelo.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    sched    = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=3)
    criterio = nn.CrossEntropyLoss(weight=pesos.to(device))

    print(f"\n[4/4] Entrenando {cfg.EPOCHS} épocas...\n")
    print(f"  {'Época':>6}  {'Pérdida':>9}  {'F1 val':>8}  {'Tiempo':>7}")
    print(f"  {'─'*40}")

    cfg.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    mejor_f1, sin_mejora = 0.0, 0

    for ep in range(1, cfg.EPOCHS+1):
        t0 = time.time()
        modelo.train(); total = 0
        for ids, labels in loader_train:
            ids, labels = ids.to(device), labels.to(device)
            optim.zero_grad()
            loss = criterio(modelo(ids), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), cfg.GRAD_CLIP)
            optim.step(); total += loss.item()

        modelo.eval(); preds, reales = [], []
        with torch.no_grad():
            for ids, labels in loader_val:
                preds  += modelo(ids.to(device)).argmax(1).cpu().tolist()
                reales += labels.tolist()

        f1 = f1_score(reales, preds, average='binary', zero_division=0)
        marca = " ✓" if f1 > mejor_f1 else ""
        print(f"  {ep:>6}  {total/len(loader_train):>9.4f}  {f1:>8.3f}  {time.time()-t0:>6.1f}s{marca}")
        sched.step(f1)

        if f1 > mejor_f1:
            mejor_f1, sin_mejora = f1, 0
            torch.save({'model_state': modelo.state_dict(), 'vocab_size': tok.vocab_size,
                        'emb_dim': cfg.EMB_DIM, 'hidden_dim': cfg.HIDDEN_DIM,
                        'num_layers': cfg.NUM_LAYERS, 'epoch': ep, 'f1': f1},
                       cfg.DIR_MODELOS / "mejor_modelo.pt")
        else:
            sin_mejora += 1
            if sin_mejora >= cfg.PACIENCIA:
                print(f"\n  ⏹  Early stop en época {ep}"); break

    print(f"\n{'═'*60}")
    print(f"  Mejor F1: {mejor_f1:.4f}")
    if mejor_f1 >= cfg.F1_MINIMO:
        print(f"  ✅ Listo para exportar → python exportar.py")
    else:
        print(f"  ⚠️  Necesitas más datos etiquetados")
    print(classification_report(reales, preds, target_names=['Legítimo','Fraude'], digits=3))

if __name__ == '__main__': main()
