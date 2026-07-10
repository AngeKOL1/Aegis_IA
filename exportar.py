"""exportar.py — Exporta el modelo de texto a TFLite para Android."""
import sys, torch
from src.config import Config
from src.modelo import ModeloFraude
cfg = Config()

def main():
    ruta = cfg.DIR_MODELOS / "mejor_modelo.pt"
    if not ruta.exists(): print(f"❌ {ruta}\n→ python entrenar.py"); sys.exit(1)
    ck = torch.load(str(ruta), map_location='cpu', weights_only=False)
    print(f"Modelo cargado — F1: {ck['f1']:.3f}")
    modelo = ModeloFraude(ck['vocab_size'], ck['emb_dim'], ck['hidden_dim'], ck['num_layers'], dropout=0.0)
    modelo.load_state_dict(ck['model_state']); modelo.eval()
    try:
        import ai_edge_torch
        tflite = ai_edge_torch.convert(modelo, (torch.zeros(1, cfg.MAX_LEN, dtype=torch.long),))
        out = cfg.DIR_MODELOS / "modelo_fraude.tflite"
        tflite.export(str(out))
        print(f"✅ TFLite: {out} ({out.stat().st_size/1024:.1f} KB)")
    except ImportError:
        out = cfg.DIR_MODELOS / "modelo_fraude.onnx"
        torch.onnx.export(modelo, torch.zeros(1,cfg.MAX_LEN,dtype=torch.long), str(out), opset_version=14)
        print(f"✅ ONNX: {out}")
    print(f"Copia también: {cfg.DIR_TOKENIZER/'vocab.json'}")

if __name__ == '__main__': main()
