"""detectar_tiempo_real.py — Detección de comportamientos sospechosos en tiempo real.
Uso: python detectar_tiempo_real.py [--camara 0] [--video ruta.mp4] [--sin-ventana]
"""
import sys, time, argparse, numpy as np
from pathlib import Path
from datetime import datetime
from collections import deque
import torch
from src.config import Config
from src.rlcnn_modelo import RLCNN
from src.video_preprocesador import VideoPreprocesador
from src.video_dataset import DatasetVideoComportamientos

COLORES = {0:(50,200,50), 1:(0,165,255), 2:(0,100,255), 3:(0,0,255), 4:(0,0,200)}
NOMBRES = list(DatasetVideoComportamientos.CLASES.keys())

def cargar_modelo(cfg):
    ruta = cfg.DIR_MODELOS / "mejor_modelo_rlcnn.pt"
    if not ruta.exists(): print(f"❌ {ruta}\n→ python entrenar_rlcnn.py"); sys.exit(1)
    ck = torch.load(str(ruta), map_location='cpu', weights_only=False)
    m  = RLCNN(ck['feature_dim'], ck['hidden_dim'], ck['n_clases'], dropout=0.0)
    m.load_state_dict(ck['model_state']); m.eval()
    prep = VideoPreprocesador(ck['ancho'], ck['alto'], ck['n_frames'])
    return m, prep, ck

def dibujar(frame, clase, conf, alerta, probas):
    import cv2
    color = COLORES[clase]
    if alerta: cv2.rectangle(frame, (0,0), (frame.shape[1]-1,frame.shape[0]-1), (0,0,255), 6)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (frame.shape[1],38), (15,15,15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, f"AEGIS | {NOMBRES[clase].upper()}  {conf:.0%}", (8,26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    y0 = frame.shape[0]-8
    for i, (n,p) in enumerate(probas.items()):
        y = y0 - i*18
        cv2.rectangle(frame, (0,y-14), (int(140*p)+2,y-2), COLORES[i], -1)
        cv2.putText(frame, f"{n[:4]} {p:.0%}", (144,y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLORES[i], 1)
    return frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camara', type=int, default=0)
    parser.add_argument('--video', type=str)
    parser.add_argument('--sin-ventana', action='store_true')
    args = parser.parse_args()
    cfg = Config()
    modelo, prep, ck = cargar_modelo(cfg)
    print(f"\nAEGIS Detector | Modelo época {ck['epoch']} | F1: {ck['f1']:.3f}")
    print(f"Umbral: {cfg.VIDEO_UMBRAL:.0%} | Presiona Q para salir\n")

    import cv2
    fuente = args.video if args.video else args.camara
    cap    = cv2.VideoCapture(fuente)
    buffer = deque(maxlen=prep.n_frames)
    Path("evidencias").mkdir(exist_ok=True)
    clase, conf, probas = 0, 0.0, {n:0.0 for n in NOMBRES}
    frame_n = 0

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok: break
            buffer.append(prep.preprocesar_frame(frame)); frame_n += 1
            if len(buffer) == prep.n_frames and frame_n % 4 == 0:
                x = torch.tensor(np.stack(list(buffer))).unsqueeze(0)
                clase, conf, probas = modelo.predecir(x)
                if clase != 0 and conf >= cfg.VIDEO_UMBRAL:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    cv2.imwrite(f"evidencias/ALERTA_{NOMBRES[clase]}_{conf:.0%}_{ts}.jpg", frame)
                    print(f"  🚨 ALERTA: {NOMBRES[clase]} {conf:.0%}")
            if not args.sin_ventana:
                display = dibujar(frame.copy(), clase, conf, clase!=0 and conf>=cfg.VIDEO_UMBRAL, probas)
                cv2.imshow("AEGIS — Detector de comportamientos", display)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
            else:
                print(f"\r  [{NOMBRES[clase].upper():13s}] {conf:.1%}", end="", flush=True)
    except KeyboardInterrupt:
        print("\n  Detenido")
    finally:
        cap.release()
        if not args.sin_ventana: cv2.destroyAllWindows()

if __name__ == '__main__': main()
