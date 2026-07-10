"""crear_datos_video.py — Genera clips de video sintéticos para probar el pipeline."""
import numpy as np, cv2
from pathlib import Path

CLASES = {
    'normal':       lambda i,f,T: cv2.circle(f,(int(30+(i/T)*164),112),18,(180,80,30),-1),
    'acecho':       lambda i,f,T: (cv2.circle(f,(112,100),18,(30,160,30),-1), cv2.circle(f,(int(112+45*np.cos(i/T*2*np.pi*0.8)),int(100+30*np.sin(i/T*2*np.pi*0.8))),16,(30,30,200),-1)),
    'manipulacion': lambda i,f,T: (cv2.circle(f,(112,112),18,(30,160,30),-1), cv2.circle(f,(int(134+5*np.sin(i*0.8)),112),16,(30,30,200),-1)),
    'arrebato':     lambda i,f,T: (cv2.circle(f,(112,112),18,(30,160,30),-1), cv2.circle(f,(int(20+(i/T)*200),112),16,(30,30,200),-1)),
    'huida':        lambda i,f,T: cv2.circle(f,(int(30+(i/T)*190),int(112+(i/T)*60)),16,(30,30,200),-1),
}

def main():
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    for nombre, fn in CLASES.items():
        Path(f"datos/video/{nombre}").mkdir(parents=True, exist_ok=True)
        for i in range(1, 13):
            out = cv2.VideoWriter(f"datos/video/{nombre}/sintetico_{i:03d}.avi", fourcc, 8, (224,224))
            for j in range(32):
                frame = np.ones((224,224,3), dtype=np.uint8)*210
                fn(j, frame, 32)
                out.write(frame)
            out.release()
        print(f"  ✓ {nombre}: 12 clips")
    print("\n✓ Dataset sintético creado. Reemplázalo con videos reales de Cajamarca.")
    print("→ python entrenar_rlcnn.py")

if __name__ == "__main__": main()
