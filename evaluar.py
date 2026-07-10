"""evaluar.py — Prueba el modelo de texto con mensajes individuales."""
import sys, argparse, torch
from src.config import Config
from src.tokenizador import Tokenizador
from src.modelo import ModeloFraude

cfg = Config()

def cargar_modelo():
    ruta = cfg.DIR_MODELOS / "mejor_modelo.pt"
    if not ruta.exists():
        print(f"❌ No encontrado: {ruta}\n→ Ejecuta: python entrenar.py")
        sys.exit(1)
    ck = torch.load(str(ruta), map_location='cpu', weights_only=False)
    m  = ModeloFraude(ck['vocab_size'], ck['emb_dim'], ck['hidden_dim'], ck['num_layers'])
    m.load_state_dict(ck['model_state']); m.eval()
    tok = Tokenizador.cargar(cfg.DIR_TOKENIZER / "vocab.json")
    return m, tok, ck

def analizar(texto, modelo, tok):
    ids   = torch.tensor([tok.encode(texto, cfg.MAX_LEN)])
    proba = modelo.predecir_proba(ids).item()
    nivel = ("🔴 ALTO RIESGO" if proba>=0.90 else "🟡 Sospechoso" if proba>=0.70 else "🟢 Legítimo")
    return proba, nivel

DEMOS = [
    "URGENTE: Su cuenta BCP será bloqueada. Llame AHORA al 01-234-5678",
    "Ganaste S/5000 en el sorteo. Envía tu DNI al 987654321",
    "Hola mamá, ya llegué a casa, los quiero mucho",
    "Tu pedido #12345 llegará mañana entre 9am y 1pm",
    "YAPE: Su cuenta fue bloqueada. Verifique en: yape-soporte.com",
]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true')
    args = parser.parse_args()
    modelo, tok, ck = cargar_modelo()
    print(f"\nModelo cargado — época {ck['epoch']} | F1: {ck['f1']:.3f}\n")

    if args.demo:
        for txt in DEMOS:
            proba, nivel = analizar(txt, modelo, tok)
            barra = "█"*int(proba*20) + "░"*(20-int(proba*20))
            print(f"  {nivel} ({proba:.1%})\n  [{barra}]\n  {repr(txt[:80])}\n")
    else:
        print("Escribe un mensaje (vacío para salir):\n")
        while True:
            txt = input("  Mensaje: ").strip()
            if not txt: break
            proba, nivel = analizar(txt, modelo, tok)
            print(f"  → {nivel} — {proba:.1%}\n")
